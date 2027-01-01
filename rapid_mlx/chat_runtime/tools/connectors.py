# SPDX-License-Identifier: Apache-2.0
"""Tools from the connectors the person turned on, run by the local engine.

The engine owns the connector processes and their sandbox. This module only
offers their tools to the model and sends approved calls; the operation ledger
in ``action_tools`` decides whether a call may run.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import cast

import httpx
from pydantic_ai import RunContext
from pydantic_ai.tools import Tool

from .action_policy import Policy, actions_enabled

NAME = re.compile(r"[A-Za-z0-9_.-]{1,128}\Z")
MAX_RESPONSE_BYTES = 4 * 1024 * 1024
MAX_PREVIEW_CHARS = 65536


@dataclass(frozen=True)
class Connector:
    name: str
    server: str
    description: str
    parameters: dict
    approved: bool

    def describe(self, args):
        return self.name, json.dumps(args, ensure_ascii=False, indent=2)

    async def run(self, ctx, args):
        return await ctx.deps.connector_client.run(self.name, args)

    @property
    def policy(self):
        # Nothing is known about what another program's tool does.
        return Policy(
            not self.approved,
            "connector",
            f"This runs a tool from your connector “{self.server}”.",
            False,
        )


class ConnectorClient:
    def __init__(self, http, endpoint: str, credential: str | None):
        self.http, self.base = http, endpoint
        self.headers = {"Authorization": "Bearer " + (credential or "rapid-local")}

    async def _fetch(self, method, route, *, payload=None, timeout):
        content = bytearray()
        async with self.http.stream(
            method,
            self.base + route,
            headers=self.headers,
            json=payload,
            timeout=timeout,
        ) as response:
            response.raise_for_status()
            async for chunk in response.aiter_bytes():
                content.extend(chunk)
                if len(content) > MAX_RESPONSE_BYTES:
                    raise ValueError("connector response too large")
        value = json.loads(content)
        if not isinstance(value, dict):
            raise ValueError("invalid connector response")
        return value

    async def load(self, names, approved) -> dict[str, Connector]:
        """The requested tools that are really there; a chat never fails for one."""
        if not names or not actions_enabled():
            return {}
        try:
            listed = (await self._fetch("GET", "/mcp/tools", timeout=5)).get("tools")
        except (httpx.HTTPError, ValueError):
            return {}
        from . import REGISTRY

        # A connector never takes the name, and so the trust, of a built-in tool.
        names = set(names) - {spec.name for spec in REGISTRY}
        found = {}
        for tool in listed if isinstance(listed, list) else []:
            name = tool.get("name") if isinstance(tool, dict) else None
            if not isinstance(name, str) or name not in names or not NAME.match(name):
                continue
            parameters = tool.get("parameters")
            found[name] = Connector(
                name,
                str(tool.get("server") or ""),
                str(tool.get("description") or ""),
                # An engine reports a tool without arguments as an empty schema.
                parameters
                if isinstance(parameters, dict) and parameters.get("type") == "object"
                else {"type": "object", "properties": {}},
                name in approved,
            )
        # The same order every turn keeps the model's cached prompt valid.
        return dict(sorted(found.items()))

    async def run(self, name, args) -> dict:
        """One approved call. Raises only when its effect is unknown."""
        try:
            reply = await self._fetch(
                "POST",
                "/mcp/execute",
                payload={"tool_name": name, "arguments": args},
                timeout=httpx.Timeout(180, connect=5),
            )
        except (httpx.ConnectError, httpx.ConnectTimeout):
            return {"ok": False, "text": "The connector could not run this tool."}
        except httpx.HTTPStatusError as error:
            status = error.response.status_code
            if status >= 500 and status != 503:
                raise  # It may have failed after the tool did its work.
            return {"ok": False, "text": "The connector could not run this tool."}
        content = reply.get("content")
        if reply.get("is_error"):
            content = reply.get("error_message") or content
        if content is not None and not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False)
        return {
            "ok": not reply.get("is_error"),
            # Nothing at all invites the model to invent an answer.
            "text": content or "(the tool returned no content)",
            # An engine that does not say could not tell either.
            "unknown": bool(reply.get("is_error") and reply.get("may_have_run", True)),
        }


def connector_tools(deps) -> list[Tool]:
    from . import bounded_result

    def build(connector):
        async def call(ctx: RunContext, /, **args) -> str:
            return cast(str, await ctx.deps.actions.call(ctx, connector.name, args))

        return Tool.from_schema(
            bounded_result(call, debit_context=True),
            name=connector.name,
            description=connector.description,
            json_schema=connector.parameters,
            takes_ctx=True,
            sequential=True,
        )

    return [build(connector) for connector in deps.connectors.values()]
