# SPDX-License-Identifier: Apache-2.0
"""Constrained JSON contains the declared fields and no invented ones."""

import copy
import json

import pytest

from rapid_mlx.api.guided import generate_declared_fields_only as close

_TEXT = {"type": "string"}


def _obj(**extra):
    return {"type": "object", "properties": {"a": _TEXT}, "required": ["a"], **extra}


def test_nested_objects_are_closed_and_the_input_is_not_changed():
    schema = {
        "type": "object",
        "properties": {
            "one": _obj(),
            "many": {"type": "array", "items": _obj()},
            "maybe": {"anyOf": [_obj(), {"type": "null"}]},
            "ref": {"$ref": "#/$defs/D"},
        },
        "$defs": {"D": _obj()},
    }
    before = copy.deepcopy(schema)
    out = close(schema)
    assert schema == before
    assert out["additionalProperties"] is False
    props = out["properties"]
    for node in (
        props["one"],
        props["many"]["items"],
        props["maybe"]["anyOf"][0],
        out["$defs"]["D"],
    ):
        assert node["additionalProperties"] is False


@pytest.mark.parametrize(
    "schema",
    [
        _obj(additionalProperties=True),
        _obj(additionalProperties=_TEXT),
        {"type": "object"},
        {"type": "object", "properties": {}},
        # Closing these would leave no valid answer.
        {"type": "object", "properties": {"a": _TEXT}, "required": ["b"]},
        _obj(minProperties=2),
        {"type": "object", "properties": {"a": False}, "minProperties": 1},
        # Another part of the schema may declare more fields.
        {"allOf": [_obj(), {"type": "object", "properties": {"b": _TEXT}}]},
        _obj(anyOf=[{"properties": {"b": _TEXT}}]),
        {**_obj(), "$ref": "#/$defs/D", "$defs": {"D": {"properties": {"b": _TEXT}}}},
        _obj(patternProperties={"^x": _TEXT}),
        _obj(unevaluatedProperties=False),
        _obj(**{"if": {}, "then": {}}),
        {"$ref": "#/$defs/D", "required": ["b"], "$defs": {"D": _obj()}},
        {"anyOf": [_obj(), {"type": "null"}], "minProperties": 2},
        # The answer must fit both sides.
        {
            "$ref": "#/$defs/D",
            "anyOf": [{"type": "object", "properties": {"b": _TEXT}}],
            "$defs": {"D": _obj()},
        },
        {
            "$ref": "#/$defs/L",
            "items": {"type": "object", "properties": {"b": _TEXT}},
            "$defs": {"L": {"type": "array", "items": _obj()}},
        },
        {
            "type": "array",
            "items": [{"$ref": "#/$defs/D", "required": ["b"]}],
            "$defs": {"D": _obj()},
        },
        # An unknown keyword may hide a schema that needs more fields.
        _obj(futureKeyword={"$ref": "#", "required": ["b"]}),
        # A literal answer may hold undeclared fields.
        _obj(const={"a": "x", "b": 1}),
        _obj(enum=[{"a": "x", "b": 1}]),
        {"type": "object", "properties": {"n": _obj()}, "const": {"n": {"b": 1}}},
    ],
)
def test_open_and_composed_schemas_are_left_as_written(schema):
    assert close(schema) == schema


def test_fields_named_like_keywords_are_not_keywords():
    schema = {
        "type": "object",
        "properties": {"not": _TEXT, "if": _TEXT, "properties": _obj()},
    }
    out = close(schema)
    assert out["additionalProperties"] is False
    assert out["properties"]["properties"]["additionalProperties"] is False


def _accepts(schema, text):
    pytest.importorskip("llguidance")
    from llguidance import LLMatcher, LLTokenizer

    grammar = LLMatcher.grammar_from_json_schema(json.dumps(close(schema)))
    tokenizer = LLTokenizer("byte")
    matcher = LLMatcher(tokenizer, grammar)
    assert not matcher.get_error()
    tokens = tokenizer.tokenize_str(text)
    return matcher.try_consume_tokens(tokens) == len(tokens) and matcher.is_accepting()


def test_grammar_refuses_an_invented_field():
    assert _accepts(_obj(), '{"a":"x"}')
    assert not _accepts(_obj(), '{"a":"x","status":false}')
    assert _accepts(_obj(additionalProperties=True), '{"a":"x","status":false}')


def test_scheduler_processor_compiles_the_closed_schema(monkeypatch):
    from rapid_mlx.api import guided, tool_grammar

    if not guided.is_guided_available():
        pytest.skip("llguidance is not installed")
    seen = {}

    class _Matcher:
        @staticmethod
        def grammar_from_json_schema(schema, overrides=None):
            seen["schema"] = json.loads(schema)
            return "{}"

    monkeypatch.setattr(guided, "LLMatcher", _Matcher)
    monkeypatch.setattr(tool_grammar, "get_lltokenizer", lambda _t: object())
    monkeypatch.setattr(tool_grammar, "model_stop_token_ids", lambda _t: ())
    monkeypatch.setattr(
        tool_grammar,
        "GrammarLogitsProcessor",
        lambda *a, **k: type("P", (), {"is_broken": lambda self: False})(),
    )
    assert guided.build_json_schema_logits_processor(object(), _obj()) is not None
    assert seen["schema"] == _obj(additionalProperties=False)


@pytest.mark.parametrize(
    "schema",
    [
        {"$ref": "#/$defs/D", "required": ["b"], "$defs": {"D": _obj()}},
        {"type": "object", "properties": {"a": _TEXT}, "const": {"a": "x", "b": 1}},
        {"type": "object", "properties": {"a": _TEXT}, "enum": [{"a": "x", "b": 1}]},
    ],
)
def test_schemas_that_need_an_undeclared_field_keep_their_answer(schema):
    assert _accepts(schema, '{"a":"x","b":1}')


def test_annotations_do_not_keep_a_schema_open():
    schema = _obj(
        title="T",
        description="d",
        default={"a": "x"},
        examples=[{"a": "x"}],
        **{"x-order": ["a"], "$schema": "https://json-schema.org/draft/2020-12/schema"},
    )
    assert close(schema)["additionalProperties"] is False
