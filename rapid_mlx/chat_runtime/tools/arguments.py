# SPDX-License-Identifier: Apache-2.0
"""Tolerate arguments a model adds to a tool that does not have them.

Small models call a search tool with options other search tools take, such as
``top_n`` or ``language``. The name and the query are right, so refusing the
call costs a model request, and a model that repeats itself runs out of them
without ever searching.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from typing import Any

from pydantic_ai.toolsets.wrapper import WrapperToolset


@dataclass(frozen=True)
class KnownArguments:
    """A tool's own validator, given only the arguments the tool has."""

    validator: Any
    names: frozenset[str]

    def _known(self, value: Any) -> Any:
        if not isinstance(value, dict):
            return value
        return {name: item for name, item in value.items() if name in self.names}

    def validate_json(self, input: str | bytes | bytearray, **options: Any) -> Any:
        try:
            value = json.loads(input)
        except ValueError:
            # Unfinished or malformed: the tool's validator says what is wrong.
            return self.validator.validate_json(input, **options)
        return self.validator.validate_json(json.dumps(self._known(value)), **options)

    def validate_python(self, input: Any, **options: Any) -> Any:
        return self.validator.validate_python(self._known(input), **options)


@dataclass
class KnownArgumentsToolset(WrapperToolset[Any]):
    """Drop unknown arguments for ``names``; every other tool stays strict.

    Meant for the web tools. An option ignored on a tool that works on the
    person's files could read or change more than the model asked for, so those
    still tell the model which arguments they have.
    """

    names: frozenset[str]

    async def get_tools(self, ctx):
        tools = await super().get_tools(ctx)
        return {
            name: replace(
                tool,
                args_validator=KnownArguments(
                    tool.args_validator,
                    frozenset(tool.tool_def.parameters_json_schema["properties"]),
                ),
            )
            if name in self.names
            else tool
            for name, tool in tools.items()
        }
