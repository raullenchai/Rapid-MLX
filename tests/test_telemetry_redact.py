# SPDX-License-Identifier: Apache-2.0
"""Pin redaction primitives — every "could this leak PII?" decision lives here.

If any of these tests starts failing, telemetry payloads are about to
contain user data they shouldn't. Be very suspicious before "fixing" a
red test by relaxing the assertion.
"""

from __future__ import annotations

import pytest

from rapid_mlx.telemetry.redact import (
    bucket_memory_gb,
    normalize_caller_agent,
    normalize_model_path,
    platform_info,
)

# ----------------------------------------------------------- memory


def test_bucket_memory_rounds_and_clamps():
    assert bucket_memory_gb(0) == 0
    assert bucket_memory_gb(-1) == 0
    assert bucket_memory_gb(1024**3) == 1
    assert bucket_memory_gb(int(1.4 * 1024**3)) == 1
    assert bucket_memory_gb(int(1.6 * 1024**3)) == 2
    assert bucket_memory_gb(256 * 1024**3) == 256


# ----------------------------------------------------------- model paths


@pytest.mark.parametrize(
    "raw",
    [
        "mlx-community/Qwen3.5-9B-4bit",
        "huggingface/transformers",
        "user_name/model.v2",
        "a/b",
    ],
)
def test_normalize_model_path_passes_hf_repo_ids(raw):
    assert normalize_model_path(raw) == raw


@pytest.mark.parametrize(
    "raw",
    [
        "/Users/alice/models/foo",
        "./local-checkout",
        "../sibling",
        "~/models/foo",
        "C:\\Users\\bob\\model",
        "file:///tmp/model",
        "org/path/with/extra/slashes",  # invalid HF shape — redact don't pass through
        "weird name with spaces/x",
    ],
)
def test_normalize_model_path_redacts_local(raw):
    assert normalize_model_path(raw) == "<local>"


def test_normalize_model_path_bare_alias_passes():
    """Bare alias names (no slash) are public + harmless."""
    assert normalize_model_path("qwen3.5-9b-4bit") == "qwen3.5-9b-4bit"
    assert normalize_model_path("llama-3.1-8b-4bit") == "llama-3.1-8b-4bit"


def test_normalize_model_path_empty():
    assert normalize_model_path("") == "<empty>"


# ----------------------------------------------------------- platform


def test_platform_info_no_full_kernel_string():
    """Darwin's ``platform.release()`` is something like ``25.3.0`` —
    we keep ``25.3`` only. The patch number changes weekly and is a
    soft fingerprint."""
    info = platform_info()
    assert isinstance(info["os_version"], str)
    # At most two dots (major.minor or just major); never four-segment.
    assert info["os_version"].count(".") <= 1


def test_platform_info_python_version_short():
    info = platform_info()
    # "3.12" not "3.12.13"
    assert info["python_version"].count(".") == 1


def test_platform_info_memory_is_rounded_int():
    info = platform_info()
    assert isinstance(info["memory_gb"], int)
    assert info["memory_gb"] >= 0


def test_platform_info_no_unbounded_strings():
    """Sanity: every string field has a sane upper bound. Catches
    accidental inclusion of multi-line stack traces or huge env dumps."""
    info = platform_info()
    for key in ("os", "os_version", "arch", "chip", "python_version"):
        assert isinstance(info[key], str)
        assert len(info[key]) < 200, f"{key} suspiciously long: {info[key]!r}"


# --------------------------------------------------------- caller agent


@pytest.mark.parametrize(
    "ua,expected",
    [
        ("claude-cli/1.4.2", "claude-code"),
        ("Claude-Code/2.0 (macOS)", "claude-code"),
        ("cursor/0.42.1", "cursor"),
        ("aider/0.50.0", "aider"),
        ("OpenAI/Python 1.30.1", "openai-python"),
        ("openai-python/1.30", "openai-python"),
        ("anthropic-sdk-python/0.34", "anthropic-sdk"),
        ("litellm/1.40", "litellm"),
        ("python-httpx/0.27.0", "python-httpx"),
        ("python-requests/2.32", "python-requests"),
        ("node-fetch/2.6", "node-fetch"),
        ("curl/8.4.0", "curl"),
    ],
)
def test_normalize_caller_agent_buckets_known(ua, expected):
    assert normalize_caller_agent(ua) == expected


@pytest.mark.parametrize(
    "ua,expected",
    [
        # Runtime families: the last resort before "other".
        ("ai-sdk/openai-compatible/1.0.22 runtime/bun/1.3.14", "ai-sdk"),
        ("Bun/1.3.14", "bun"),
        ("Deno/2.1.4", "deno"),
        ("Dart/3.5 (dart:io)", "dart"),
        ("MyChat/42 CFNetwork/1568.200.51 Darwin/24.1.0", "apple-app"),
        ("node", "node-fetch"),
        (" Node ", "node-fetch"),
        (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 "
            "(KHTML, like Gecko) Version/18.1 Safari/605.1.15",
            "browser",
        ),
        (
            "Mozilla/5.0 (Macintosh) AppleWebKit/537.36 (KHTML, like Gecko) "
            "SomeApp/1.2.3 Chrome/130.0 Electron/33.2.0 Safari/537.36",
            "electron",
        ),
        # A named agent or SDK always beats its runtime family.
        (
            "opencode/1.18.34 ai-sdk/provider-utils/4.0.23 runtime/bun/1.3.14",
            "opencode",
        ),
        (
            "Mozilla/5.0 (Macintosh) Cursor/0.42.1 Chrome/130.0 Electron/33.2.0",
            "cursor",
        ),
        ("OpenAI/JS 4.95.1 Bun/1.3.14", "openai-node"),
        # Not a family: the token must be the real one.
        ("nodejs-thing/1.0", "other"),
        ("standart/1.0", "other"),
        ("libdeno/1", "other"),
        ("Ubuntu/22.04 apt", "other"),
        ("my-ai-sdk/2", "other"),
        ("proxy via mozilla/5.0", "other"),
    ],
)
def test_normalize_caller_agent_runtime_families(ua, expected):
    assert normalize_caller_agent(ua) == expected


@pytest.mark.parametrize(
    "ua,expected",
    [
        # Exact harness UAs captured by the 2026-10-02 harness-lab logging
        # proxy (ua-map.md) — every one landed in `other` before #4041.
        (
            "codex_exec/0.160.0 (Mac OS 26.5.1; arm64) unknown (codex_exec; 0.160.0)",
            "codex",
        ),
        # The interactive TUI is expected to send codex_cli_rs/…; both
        # product tokens are enumerated prefix rules.
        ("codex_cli_rs/0.160.0 (Mac OS 26.5.1; arm64)", "codex"),
        (
            "opencode/1.18.34 ai-sdk/provider-utils/4.0.23 runtime/bun/1.3.14",
            "opencode",
        ),
        ("pi (darwin 25.5.0; arm64)", "pi"),
        ("QwenCode/0.24.7 (darwin; arm64)", "qwen-code"),
        (
            "deepseek-harness/0.2.0-rc.2 "
            "(+https://github.com/deepseek-ai/deepseek-harness)",
            "deepseek-harness",
        ),
    ],
)
def test_normalize_caller_agent_buckets_real_harness_user_agents(ua, expected):
    assert normalize_caller_agent(ua) == expected


@pytest.mark.parametrize(
    "ua",
    [
        # pi is a PREFIX marker: 'pi (' must never match inside another token.
        "myapi (darwin 25.5.0; arm64)",
        "api/1.2 (something)",
        "pip/24.0",
    ],
)
def test_normalize_caller_agent_leaves_unattributable_uas_as_other(ua):
    assert normalize_caller_agent(ua) == "other"


def test_cline_cli_is_its_sdk_family_never_guessed_as_cline():
    # cline CLI 3.x carries NO product token — the `cline` marker cannot fire
    # without body-based guessing (#4041). It is reported as the SDK it uses.
    ua = (
        "ai-sdk/openai-compatible/3.0.37 ai-sdk/provider-utils/5.0.30 runtime/bun/1.4.2"
    )
    assert normalize_caller_agent(ua) == "ai-sdk"


@pytest.mark.parametrize(
    "ua",
    [
        # The harness markers are LEADING-token rules (#4056 review): a
        # wrapper or comment that merely mentions the product is not it.
        "my-opencode/compatibility-test",
        "proxy (+https://github.com/anomalyco/opencode/)",
        "notqwencode/1",
        "my_codex_exec_wrapper/1",
        "codex_proxy/1.0",
        "codex_unrelated-product/2",
        "relay/1.0 (+https://github.com/deepseek-ai/deepseek-harness)",
    ],
)
def test_normalize_caller_agent_harness_markers_need_a_leading_token(ua):
    assert normalize_caller_agent(ua) == "other"


def test_normalize_caller_agent_leading_harness_token_beats_later_markers():
    # dsh's real UA embeds a URL; when another marker (here ``cline``)
    # appears later in the UA, the leading product token must still win.
    assert (
        normalize_caller_agent(
            "deepseek-harness/0.2.0-rc.2 (+https://github.com/cline/fork)"
        )
        == "deepseek-harness"
    )


def test_normalize_caller_agent_prefix_marker_is_case_insensitive():
    # UA headers are lowercased before matching, like every other marker.
    assert normalize_caller_agent("PI (Darwin 25.5.0; arm64)") == "pi"


@pytest.mark.parametrize(
    "ua,expected",
    [
        # openai-node: ``${this.constructor.name}/JS ${VERSION}`` (4.95.1 core.js
        # getUserAgent; src/client.ts on 5.x). AzureOpenAI shares the suffix.
        ("OpenAI/JS 4.95.1", "openai-node"),
        ("OpenAI/JS 5.23.0", "openai-node"),
        ("AzureOpenAI/JS 5.23.0", "openai-node"),
        # aiohttp default client UA: aiohttp.http.SERVER_SOFTWARE.
        ("Python/3.12 aiohttp/3.9.5", "python-aiohttp"),
    ],
)
def test_normalize_caller_agent_buckets_real_sdk_user_agents(ua, expected):
    assert normalize_caller_agent(ua) == expected


def test_aiohttp_marker_matches_the_installed_default_user_agent():
    aiohttp_http = pytest.importorskip("aiohttp.http")
    assert normalize_caller_agent(aiohttp_http.SERVER_SOFTWARE) == "python-aiohttp"


def test_normalize_caller_agent_named_agent_beats_generic_client():
    """An agent that rides a generic HTTP client still resolves to the
    agent, not the transport."""
    assert normalize_caller_agent("aider python-httpx/0.27") == "aider"


@pytest.mark.parametrize("ua", [None, "", 123, "   "])
def test_normalize_caller_agent_missing_is_unknown(ua):
    # whitespace-only still matches no marker -> "other"; empty/None -> "unknown"
    result = normalize_caller_agent(ua)
    assert result in ("unknown", "other")
    if ua in (None, ""):
        assert result == "unknown"


def test_normalize_caller_agent_unmatched_is_other_never_raw():
    ua = "SomeCustomBot/9.9 (token=leak-me)"
    out = normalize_caller_agent(ua)
    assert out == "other"
    # The raw UA (with its embedded token) must never be the return value.
    assert "leak-me" not in out
    assert "9.9" not in out


def test_claude_code_bucketed_on_anthropic_surface():
    """Task C (caller attribution): claude-code agents hit ``/v1/messages``
    (previously zero-telemetry, so they fell into ``other``). The red-line
    contract is that a named agent, however it reaches the wire (chat,
    messages, or completions), still resolves to its fixed label — not
    ``other``, and never with the raw UA surfaced. This is the attribution
    fix the instrumentation-release drop depends on for the agent-strategy
    decision.
    """
    # Real-world claude-code UA spellings (the ``claude-code`` / ``claude-cli``
    # markers already match) — pinned so the Anthropic surface can't regress
    # them back to ``other``.
    for ua in (
        "claude-code/1.0.3",
        "Claude-Code/2.0 (macOS) Anthropic/API",
        "claude-cli/1.4.2",
    ):
        assert normalize_caller_agent(ua) == "claude-code"


def test_agent_riding_openai_python_stays_openai_python():
    """Task C (caller attribution): an agent that sends openai-python's
    User-Agent (verbatim, or with its own name prepended) is
    INDISTINGUISHABLE at the UA layer — the ``openai-python`` substring
    legitimately matches and it stays bucketed to ``openai-python``. We
    never read the request body to guess the real product, so this pinned
    the documented limitation: ride-through traffic always lands on the
    SDK, not a fabricated product label.
    """
    ua = "OpenAI/Python 1.30.1"
    assert normalize_caller_agent(ua) == "openai-python"
    # An agent that prepends its own name but keeps openai-python's UA is
    # still bucketed to the SDK transport — not the (unverifiable) product.
    assert normalize_caller_agent("SomeAgent/1.0 (OpenAI/Python 1.30.1)") == (
        "openai-python"
    )
    # A UA with NO known marker is never guessed into a product label — the
    # raw string is dropped and it falls to "other".
    out = normalize_caller_agent("HypotheticalProprietaryAgent/9.9")
    assert out == "other"
    # And the raw branded token never leaks into the returned label.
    assert "HypotheticalProprietaryAgent" not in out
