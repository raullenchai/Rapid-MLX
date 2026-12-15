# SPDX-License-Identifier: Apache-2.0
"""Wire-level contract for the ``/v1/embeddings`` response encoder.

``perf(embeddings): serialize the /v1/embeddings response once`` replaced
"one ``EmbeddingData`` per row -> ``EmbeddingResponse`` -> ``model_dump`` ->
``JSONResponse``" with "one float32 numpy view -> ``orjson.dumps`` ->
``Response``". The encoder is the thing that changed, so these tests pin the
bytes rather than the parsed shape: what a vector store receives must stay
readable, and every field that is not a float must be identical.

The oracle is :func:`_legacy_body`, the pre-patch serializer reproduced
verbatim. That is deliberately a copy instead of a call into the route: the
point of the test is that the new path agrees with the old one.

Coverage the swap needs:

* float vectors parse back bit-identical as float32 (and the payload is
  materially smaller, which is the point of the float32 view)
* ``encoding_format=base64`` is byte-identical to the previous ``struct.pack``
  encoder
* the ``_orjson is None`` fallback is byte-identical to the previous path
* ``dimensions`` truncation + renormalization is unchanged
* NaN / inf is still an error, never ``null`` — in both encoders
"""

from __future__ import annotations

import base64
import json
import math
import struct
from unittest.mock import MagicMock

import numpy as np
import pytest

pytestmark = pytest.mark.requires_mlx

from fastapi.responses import JSONResponse  # noqa: E402

from rapid_mlx.api.models import (  # noqa: E402
    EmbeddingData,
    EmbeddingResponse,
    EmbeddingUsage,
)
from rapid_mlx.routes import embeddings as emb_route  # noqa: E402
from tests.test_embeddings_route import _build_embed_app  # noqa: E402


def _f32(*values: float) -> list[float]:
    """Python floats rounded through float32, as ``EmbeddingEngine.embed`` returns.

    Several of these values have no short float64 repr (``0.1`` becomes
    ``0.10000000149011612``), which is exactly what makes the payload shrink.
    """
    return [float(np.float32(v)) for v in values]


VECTORS = [
    _f32(0.1, 0.2, -0.3, 1e-07, 0.5),
    _f32(0.3, -0.2, 0.1, -1e-07, 0.25),
    _f32(1.0, -1.0, 0.75, -0.125, 1e-08),
]
PROMPT_TOKENS = 11


def _legacy_body(
    vectors,
    *,
    model_name: str,
    prompt_tokens: int,
    dimensions: int | None = None,
    encoding_format: str = "float",
) -> bytes:
    """Pre-patch ``build_response``: pydantic models + ``model_dump`` + JSONResponse."""
    rows: list[list[float]] = [list(v) for v in vectors]
    if dimensions is not None:
        truncated: list[list[float]] = []
        for vec in rows:
            sliced = vec[:dimensions]
            norm = math.sqrt(sum(x * x for x in sliced))
            if norm > 0:
                sliced = [x / norm for x in sliced]
            truncated.append(sliced)
        rows = truncated

    if encoding_format == "base64":
        data = [
            EmbeddingData(
                index=i,
                embedding=base64.b64encode(struct.pack(f"<{len(v)}f", *v)).decode(
                    "ascii"
                ),
            )
            for i, v in enumerate(rows)
        ]
    else:
        data = [EmbeddingData(index=i, embedding=list(v)) for i, v in enumerate(rows)]

    response = EmbeddingResponse(
        data=data,
        model=model_name,
        usage=EmbeddingUsage(prompt_tokens=prompt_tokens, total_tokens=prompt_tokens),
    )
    return JSONResponse(response.model_dump(mode="json")).body


def _post(monkeypatch, vectors, payload_extra=None, *, without_orjson=False):
    """POST through the real route with a stubbed engine; returns the response."""
    engine = MagicMock()
    engine.model_name = "stub-embed"
    engine.embed.return_value = [list(v) for v in vectors]
    engine.count_tokens.return_value = PROMPT_TOKENS
    client, restore = _build_embed_app(
        monkeypatch, engine, embedding_model_locked="stub-embed"
    )
    saved_orjson = emb_route._orjson
    if without_orjson:
        emb_route._orjson = None
    try:
        return client.post(
            "/v1/embeddings",
            json={
                "model": "stub-embed",
                "input": ["a"] * len(vectors),
                **(payload_extra or {}),
            },
        )
    finally:
        emb_route._orjson = saved_orjson
        restore()


def _rows(response) -> np.ndarray:
    return np.array([d["embedding"] for d in response.json()["data"]], dtype=np.float32)


def test_float_vectors_are_bit_identical_as_float32(monkeypatch):
    """The shorter decimals are the *same* binary values, not a precision loss.

    ``EmbeddingEngine.embed`` hands the route Python floats that came out of
    float32 activations, so emitting ``repr(float32)`` instead of the float64
    round-trip changes the text, never the number.
    """
    r = _post(monkeypatch, VECTORS)
    assert r.status_code == 200, r.text
    assert r.headers["content-type"].startswith("application/json")

    body = r.json()
    assert np.array_equal(_rows(r), np.asarray(VECTORS, dtype=np.float32))
    assert [d["index"] for d in body["data"]] == [0, 1, 2]
    assert [d["object"] for d in body["data"]] == ["embedding"] * 3
    assert body["object"] == "list"
    assert body["usage"] == {
        "prompt_tokens": PROMPT_TOKENS,
        "total_tokens": PROMPT_TOKENS,
    }


def test_float_payload_is_smaller_than_the_float64_repr(monkeypatch):
    """Regression guard for *why* the swap pays: 17 digits became 8."""
    vectors = [
        [float(v) for v in row]
        for row in np.random.default_rng(11)
        .standard_normal((64, 96))
        .astype(np.float32)
    ]
    r = _post(monkeypatch, vectors)
    assert r.status_code == 200, r.text
    legacy = _legacy_body(
        vectors, model_name=r.json()["model"], prompt_tokens=PROMPT_TOKENS
    )
    assert len(r.content) < len(legacy) * 0.7, (
        f"expected a materially smaller payload, got {len(r.content)} vs {len(legacy)}"
    )
    assert np.array_equal(_rows(r), np.asarray(vectors, dtype=np.float32))


def test_base64_rows_are_byte_identical_to_the_previous_encoder(monkeypatch):
    """``struct.pack`` -> ``ndarray.tobytes()`` must not move a single byte."""
    r = _post(monkeypatch, VECTORS, {"encoding_format": "base64"})
    assert r.status_code == 200, r.text
    legacy = _legacy_body(
        VECTORS,
        model_name=r.json()["model"],
        prompt_tokens=PROMPT_TOKENS,
        encoding_format="base64",
    )
    assert r.content == legacy

    # And the rows still decode as float32 little-endian of the right width.
    for d, vec in zip(r.json()["data"], VECTORS):
        raw = base64.b64decode(d["embedding"])
        assert len(raw) == 4 * len(vec)
        assert struct.unpack(f"<{len(vec)}f", raw) == tuple(np.float32(vec))


def test_no_orjson_fallback_is_byte_identical_to_the_previous_path(monkeypatch):
    """With ``orjson`` unimportable the route must emit exactly the old bytes.

    ``_orjson`` is the module-level binding the route reads, so patching it
    covers both a wheel-less install and the shipped path.
    """
    for extra in (None, {"encoding_format": "base64"}, {"dimensions": 3}):
        r = _post(monkeypatch, VECTORS, extra, without_orjson=True)
        assert r.status_code == 200, r.text
        legacy = _legacy_body(
            VECTORS,
            model_name=r.json()["model"],
            prompt_tokens=PROMPT_TOKENS,
            dimensions=(extra or {}).get("dimensions"),
            encoding_format=(extra or {}).get("encoding_format", "float"),
        )
        assert r.content == legacy, (
            f"fallback diverged from the old encoder for {extra}"
        )


def test_dimensions_truncation_is_renormalised_and_unchanged(monkeypatch):
    """MRL slicing + L2 renormalization must survive the serializer swap."""
    dims = 3
    r = _post(monkeypatch, VECTORS, {"dimensions": dims})
    assert r.status_code == 200, r.text
    rows = _rows(r)
    assert rows.shape == (len(VECTORS), dims)

    want = np.asarray(VECTORS, dtype=np.float64)[:, :dims]
    want = want / np.linalg.norm(want, axis=1, keepdims=True)
    assert np.allclose(rows, want, rtol=0, atol=2e-7), "truncated vectors diverged"
    assert np.allclose(np.linalg.norm(rows, axis=1), 1.0, atol=1e-6)

    legacy = _legacy_body(
        VECTORS,
        model_name=r.json()["model"],
        prompt_tokens=PROMPT_TOKENS,
        dimensions=dims,
    )
    assert np.array_equal(
        np.array(
            [d["embedding"] for d in json.loads(legacy)["data"]], dtype=np.float32
        ),
        rows,
    )


@pytest.mark.parametrize("without_orjson", [False, True], ids=["orjson", "stdlib-json"])
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_vectors_are_rejected_not_written_as_null(
    monkeypatch, without_orjson, bad
):
    """``allow_nan=False`` parity.

    The route used to fail inside ``json.dumps``; ``orjson`` does not, it writes
    ``null``. A NaN embedding delivered as ``null`` is silent corruption of a
    vector store, so ``_float32_rows`` raises and the route turns that into its
    standard 500.
    """
    vectors = [_f32(0.5, 0.5, 0.5, 0.5), [0.25, 0.25, bad, 0.25]]
    r = _post(monkeypatch, vectors, without_orjson=without_orjson)
    assert r.status_code == 500, r.text
    body = r.json()
    assert "data" not in body, "a non-finite batch was serialized anyway"
    assert body["error"]["message"], "the 500 must still be an OpenAI-shaped envelope"


def test_row_order_and_indexing_survive_the_comprehension_rewrite(monkeypatch):
    """Distinct rows must stay distinguishable and in request order."""
    vectors = [_f32(0.9, 0.1), _f32(0.1, 0.9), _f32(0.5, 0.5)]
    r = _post(monkeypatch, vectors)
    assert r.status_code == 200, r.text
    assert _rows(r).tolist() == np.asarray(vectors, dtype=np.float32).tolist()
    assert [d["index"] for d in r.json()["data"]] == [0, 1, 2]
