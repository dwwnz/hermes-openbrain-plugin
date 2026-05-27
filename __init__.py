"""OpenBrain memory provider for Hermes.

Automatically injects the dialectic supplement into the system prompt
at session start, tracks session turns, and triggers synthesis at
session end — all via the OpenBrain MCP server (streamable HTTP transport).

No model instruction required: the supplement is injected programmatically
via the MemoryManager.build_system_prompt() path before any LLM call.
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import json
import logging
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

from agent.memory_provider import MemoryProvider

logger = logging.getLogger(__name__)

_DEFAULT_MCP_URL = "http://localhost:8081/mcp"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_mcp_credentials(hermes_home: Optional[str] = None) -> tuple[str, str]:
    """Return (url, bearer_token) from Hermes config.yaml."""
    try:
        cfg_path = Path(hermes_home or "~/.hermes").expanduser() / "config.yaml"
        import yaml  # bundled with hermes-agent
        with open(cfg_path) as f:
            cfg = yaml.safe_load(f) or {}
        mcp_cfg = cfg.get("mcp_servers", {}).get("openbrain", {})
        url = mcp_cfg.get("url") or _DEFAULT_MCP_URL
        auth = mcp_cfg.get("headers", {}).get("Authorization", "")
        token = auth.removeprefix("Bearer ").strip()
        return url, token
    except Exception:
        return _DEFAULT_MCP_URL, ""


async def _mcp_tool_call(url: str, token: str, tool_name: str, args: dict, *, timeout: float = 30.0) -> dict:
    """Call one tool on the OpenBrain streamable-HTTP MCP endpoint."""
    from mcp.client.streamable_http import streamablehttp_client
    from mcp import ClientSession

    headers: dict[str, str] = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    async with streamablehttp_client(url, headers=headers, timeout=timeout) as (read, write, _):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool(tool_name, args)

    if result.content:
        text = result.content[0].text
        try:
            return json.loads(text)
        except Exception:
            return {"text": text}
    return {}


def _run_in_thread(coro) -> Any:
    """Run an async coroutine in a dedicated background thread with its own loop.

    Safe to call from both sync and async contexts: the coroutine always runs
    in a fresh thread, never in the caller's event loop.
    """
    result_box: list = []
    error_box: list = []

    def _worker():
        try:
            result_box.append(asyncio.run(coro))
        except Exception as exc:
            error_box.append(exc)

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    t.join(timeout=35)  # slightly over max tool timeout

    if error_box:
        raise error_box[0]
    if not result_box:
        raise TimeoutError("OpenBrain MCP call timed out")
    return result_box[0]


# ---------------------------------------------------------------------------
# Provider
# ---------------------------------------------------------------------------

class OpenBrainProvider(MemoryProvider):
    """Injects the dialectic supplement + tracks sessions via OpenBrain MCP."""

    @property
    def name(self) -> str:
        return "openbrain"

    def __init__(self) -> None:
        self._url: str = _DEFAULT_MCP_URL
        self._token: str = ""
        self._ob_session_id: Optional[str] = None  # OpenBrain session UUID
        self._supplement: str = ""
        self._turn_pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="ob-turn"
        )

    # -- Core lifecycle -------------------------------------------------------

    def is_available(self) -> bool:
        """Ping the MCP server health endpoint."""
        try:
            import httpx
            health_url = _DEFAULT_MCP_URL.replace("/mcp", "/health")
            r = httpx.get(health_url, timeout=3)
            return r.status_code == 200
        except Exception:
            return False

    def initialize(self, session_id: str, **kwargs) -> None:
        hermes_home = kwargs.get("hermes_home")
        self._url, self._token = _load_mcp_credentials(hermes_home)

        # Start an OpenBrain session
        try:
            result = _run_in_thread(
                _mcp_tool_call(self._url, self._token, "start_session", {"agent": "hermes"})
            )
            self._ob_session_id = result.get("session_id")
            logger.info("OpenBrain: session started → %s", self._ob_session_id)
        except Exception as exc:
            logger.warning("OpenBrain: start_session failed — %s", exc)

        # Fetch the dialectic supplement (cached after first generation)
        try:
            result = _run_in_thread(
                _mcp_tool_call(self._url, self._token, "get_dialectic_supplement", {"agent": "hermes"})
            )
            self._supplement = result.get("supplement", "")
            if self._supplement:
                logger.info("OpenBrain: supplement loaded (%d chars)", len(self._supplement))
            else:
                logger.info("OpenBrain: no supplement yet (peer model may be empty)")
        except Exception as exc:
            logger.warning("OpenBrain: get_dialectic_supplement failed — %s", exc)

    def system_prompt_block(self) -> str:
        """Return the dialectic supplement to inject into the system prompt."""
        return self._supplement or ""

    def prefetch(self, query: str, *, session_id: str = "") -> str:
        """Return a query-specific supplement to inject as per-turn context."""
        if not query or not query.strip():
            return ""
        try:
            result = _run_in_thread(
                _mcp_tool_call(self._url, self._token, "get_query_supplement", {
                    "query": query[:400],
                    "agent": "hermes",
                }, timeout=8.0)
            )
            return result.get("supplement", "")
        except Exception as exc:
            logger.debug("OpenBrain: get_query_supplement failed — %s", exc)
        return ""

    def sync_turn(self, user_content: str, assistant_content: str, *, session_id: str = "") -> None:
        """Log a completed turn to OpenBrain asynchronously."""
        if not self._ob_session_id:
            return
        sid = self._ob_session_id
        url, token = self._url, self._token

        def _log_turn() -> None:
            async def _async() -> None:
                from mcp.client.streamable_http import streamablehttp_client
                from mcp import ClientSession
                headers = {"Authorization": f"Bearer {token}"} if token else {}
                async with streamablehttp_client(url, headers=headers, timeout=20) as (r, w, _):
                    async with ClientSession(r, w) as s:
                        await s.initialize()
                        await s.call_tool("add_session_turn", {
                            "session_id": sid,
                            "role": "human",
                            "content": user_content[:800],
                        })
                        await s.call_tool("add_session_turn", {
                            "session_id": sid,
                            "role": "assistant",
                            "content": assistant_content[:800],
                        })
            try:
                asyncio.run(_async())
            except Exception as exc:
                logger.debug("OpenBrain: add_session_turn failed — %s", exc)

        self._turn_pool.submit(_log_turn)

    def on_session_end(self, messages: List[Dict[str, Any]]) -> None:
        """Trigger OpenBrain synthesis for this session (async, up to 120s)."""
        if not self._ob_session_id:
            return
        sid = self._ob_session_id
        url, token = self._url, self._token

        def _end_session() -> None:
            async def _async() -> None:
                from mcp.client.streamable_http import streamablehttp_client
                from mcp import ClientSession
                headers = {"Authorization": f"Bearer {token}"} if token else {}
                async with streamablehttp_client(url, headers=headers, timeout=130) as (r, w, _):
                    async with ClientSession(r, w) as s:
                        await s.initialize()
                        await s.call_tool("end_session", {"session_id": sid})
                        logger.info("OpenBrain: synthesis complete for session %s", sid)
            try:
                asyncio.run(_async())
            except Exception as exc:
                logger.debug("OpenBrain: end_session failed — %s", exc)

        # Synthesis can take up to 120s — run in a daemon thread so it
        # doesn't hold up Hermes process exit.
        threading.Thread(target=_end_session, daemon=True, name="ob-synthesis").start()

    def on_session_switch(
        self, new_session_id: str, *, reset: bool = False, **kwargs
    ) -> None:
        """Start a fresh OpenBrain session when the conversation resets."""
        if not reset:
            return
        try:
            result = _run_in_thread(
                _mcp_tool_call(self._url, self._token, "start_session", {"agent": "hermes"})
            )
            self._ob_session_id = result.get("session_id")
            logger.info("OpenBrain: new session after reset → %s", self._ob_session_id)
        except Exception as exc:
            logger.debug("OpenBrain: session switch failed — %s", exc)

    def get_tool_schemas(self) -> List[Dict[str, Any]]:
        # All OpenBrain tools are already exposed via the MCP server config.
        # No need to re-expose them here — avoids schema bloat / duplication.
        return []

    def shutdown(self) -> None:
        self._turn_pool.shutdown(wait=False, cancel_futures=True)


def register(ctx) -> None:
    ctx.register_memory_provider(OpenBrainProvider())
