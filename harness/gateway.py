"""
Model-agnostic LLM Gateway with prefix caching, token tracking, budget enforcement,
and exponential backoff for all provider API calls.

This module implements:
    - BaseLLM abstract interface for any provider (OpenAI, Anthropic, DeepSeek, Ollama)
    - Provider-specific HTTP clients with async httpx transport
    - Token usage extraction parsers for each provider's response payload shape
    - Prefix caching anchor utility — ensures system prompts are locked at messages[0]
    - Pre-flight context window guardrail (85% threshold with aggressive truncation)
    - Token-budget-aware dispatch: refuses calls when budget_remaining_usd <= 0
    - Exponential backoff with random jitter for HTTP 429 rate limit handling
    - Model auto-selection based on node role and .harness_config.json routing rules
"""

from __future__ import annotations

import asyncio
import datetime as _dt
import hashlib
import json
import logging
import os
import random
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from enum import Enum
from collections.abc import Sequence
from typing import Any, Awaitable, Callable, Optional, Union

import httpx

from harness import infra as _infra

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 1. Data Types
# ---------------------------------------------------------------------------

class NodeRole(Enum):
    """Identifies which graph node is making the LLM call."""
    PLANNING = "planning"
    PATCHING = "patching"
    REPAIR = "repair"
    HUMAN_INTERVENTION = "human_intervention"
    DOC_REVIEWER = "doc_reviewer"
    CODE_REVIEWER = "code_reviewer"
    # Requirement gap-fill (P2): DECOMPOSITION drafts covering stories for
    # requirements decomposition left untraced; DECOMPOSITION_REVIEWER reviews
    # those drafts before they're written into the spec. Two independently-
    # routable roles so an operator can point generation and review at
    # different models (config.json model_routing.decomposition_* /
    # decomposition_reviewer_*). DECOMPOSITION defaults to the planning model
    # when unconfigured; DECOMPOSITION_REVIEWER empty == review skipped.
    DECOMPOSITION = "decomposition"
    DECOMPOSITION_REVIEWER = "decomposition_reviewer"
    # Auxiliary judgment calls (patcher-rejection diagnosis, HITL
    # escalation summary, autofix classification). They reuse the cheap
    # repair model but ship a tiny prompt with no shared system message,
    # so binding them to REPAIR's cache-drift key flips the recorded
    # prefix hash back and forth every call and forces auto-cache
    # misses on the real repair-loop dispatch. Distinct role → distinct
    # ``(session, role)`` drift bucket.
    JUDGMENT = "judgment"


class EmptyLLMResponseError(RuntimeError):
    """Raised by the gateway when the provider returns an empty content body
    after every retry. Distinct from generic RuntimeError so callers
    (repair / HITL routers) can short-circuit to a clear operator message
    instead of looping for several rounds while the provider stays silent.
    """


class BudgetTooLowError(RuntimeError):
    """Raised by the gateway's pre-flight budget estimate when the projected
    cost of a single call already exceeds the remaining budget. Stops the
    advisory hard-cap from being silently overspent by a single big call.
    """


class _SkipDriftDetection(Exception):
    """Internal control-flow signal: bail out of the prefix-drift block
    without logging a warning. Used to skip drift tracking for roles
    (JUDGMENT) whose prompts are intentionally one-shot.
    """


@dataclass
class TokenUsage:
    """Extracted token usage metadata from a single LLM response.

    **One canonical convention, enforced at the provider boundary.** The
    four token fields partition the call with no overlap:

    - ``input_tokens``          — prompt tokens billed at the FULL input rate
                                  (i.e. cache MISSES only). Never includes
                                  cache reads or cache writes.
    - ``cached_tokens``         — cache *reads*, billed at the discounted
                                  cached input rate.
    - ``cache_creation_tokens`` — tokens written into the cache for the first
                                  time. Anthropic charges these at a surcharge
                                  (~1.25x input); other providers leave it 0.
    - ``output_tokens``         — completion tokens, reasoning/thinking
                                  tokens included (every provider folds
                                  reasoning into its completion count).

    The wire formats disagree about this, which is exactly why the
    normalisation lives here rather than in each consumer. Anthropic reports
    ``input_tokens`` already net of cache reads; DeepSeek and OpenAI report a
    ``prompt_tokens`` TOTAL that *includes* its cache hits. Before 2026-11-05
    the field simply carried whatever the provider said, so its meaning
    depended on which model happened to serve the call -- and every consumer
    that treated the number as one thing was wrong for half the providers.

    ``metrics.SessionMetrics.cache_hit_rate`` was the visible casualty:
    ``cached / (cached + tokens_in)`` is right under this convention and
    double-counts the hits under DeepSeek's, so a genuine 79% hit rate was
    displayed as 44% for every DeepSeek run. The ratio is a prefix-health
    gauge with a documented 0.50 floor, so it read as a permanently broken
    prefix while the cache was in fact working. Fixing the gauge's formula
    would have broken it for Anthropic; normalising the input fixes both.

    Use ``prompt_tokens`` when you want "how big was the prompt" -- that is
    the sum, and it is what a provider's own dashboard shows.
    """
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    cache_creation_tokens: int = 0
    model_name: str = ""
    cost_usd: float = 0.0
    #: True when ``cost_usd`` is an ESTIMATE rather than a figure derived
    #: from a usage block the provider actually returned. Set for attempts
    #: that were billed but whose response we never read (see
    #: ``LLMGateway._charge_unread_attempt``). Keeps an estimate from being
    #: mistaken for a measurement in any downstream total.
    cost_is_estimated: bool = False

    @property
    def prompt_tokens(self) -> int:
        """Total prompt size: cache misses + cache reads + cache writes.

        This is the number a provider dashboard reports as input, and the
        one to put in a log line about prompt size. ``input_tokens`` alone
        is the full-rate billable slice, which on a cache-warm harness run
        is a small fraction of the prompt.
        """
        return self.input_tokens + self.cached_tokens + self.cache_creation_tokens

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cached_tokens": self.cached_tokens,
            "cache_creation_tokens": self.cache_creation_tokens,
            "prompt_tokens": self.prompt_tokens,
            "model_name": self.model_name,
            "cost_usd": self.cost_usd,
            "cost_is_estimated": self.cost_is_estimated,
        }


def truncation_nudge(kind: str = "output") -> str:
    """Retry text for a response that was cut off by the output cap.

    The failure mode this exists to prevent is naming the WRONG cause. When
    a truncated JSON payload fails to parse, the obvious message is "your
    JSON was invalid" — and a model told that will re-emit the same
    oversized payload and truncate again in exactly the same place.
    decomposition.py did this: ``parse_error = f"invalid_json: {exc}"`` on
    a response that was never invalid, only unfinished.

    ``kind`` selects the shape being asked for so the instruction can name
    something concrete to cut.
    """
    what = {
        "json": (
            "Emit a SMALLER payload: fewer items, shorter descriptions, no "
            "optional fields you were padding with. A compact document that "
            "parses is correct; a thorough one that stops mid-string is not "
            "usable at all."
        ),
        "patch": (
            "Emit FEWER blocks — one file at a time if necessary — and close "
            "every block you open. A single complete block is worth more "
            "than five that end mid-file."
        ),
        "tests": (
            "Emit a SHORTER suite: far fewer test functions, no exhaustive "
            "permutations, no generated or synthetic inputs. A small "
            "complete file is correct; a large truncated one is discarded."
        ),
    }.get(kind, (
        "Emit a SHORTER response and finish it. Partial output cannot be "
        "used at all."
    ))
    return (
        "Your previous response was cut off by the output token limit "
        "before it finished — it was not rejected, and nothing about its "
        f"content was wrong so far as it went. {what}"
    )


@dataclass
class LLMResponse:
    """Standardized response from any LLM provider."""
    content: str
    usage: TokenUsage
    model: str
    finish_reason: str = "stop"
    raw_response: dict[str, Any] = field(default_factory=dict)
    # B6 — structured tool-use bridge. Providers that support native
    # function/tool calling (Anthropic Messages API, OpenAI / DeepSeek /
    # Ollama OpenAI-compat) populate this list when the LLM emitted
    # ``tool_use`` / ``tool_calls`` blocks instead of (or alongside)
    # text patches. Shape: ``[{"name": str, "input": dict[str, Any],
    # "id": str | None}]``. Empty list means no tool calls — caller
    # should fall back to parsing ``content`` as the text DSL. Today
    # only the schema exists; provider wiring is gated behind
    # ``GatewayConfig.use_structured_tools`` and added in a follow-up.
    tool_calls: list[dict[str, Any]] = field(default_factory=list)

    @property
    def truncated(self) -> bool:
        """True when the provider stopped because the output cap was hit.

        Distinct from every other failure: the model did not decline, error,
        or misunderstand — it ran out of room mid-write. Callers that parse
        structured output (JSON, the patch DSL) must treat this differently
        from a parse error, because the remedy is "emit less", not "emit it
        correctly". See :func:`truncation_nudge`.
        """
        return str(self.finish_reason or "") == "length"
    # Reasoning-model chain-of-thought. Populated when the provider
    # surfaces internal reasoning tokens separately from final ``content``
    # (OpenAI-compat: ``message.reasoning_content`` or ``message.thinking``;
    # Anthropic: ``type="thinking"`` content blocks). These tokens are
    # billed in ``usage.output_tokens`` even though they don't appear in
    # ``content`` — without this field they show up as "tokens charged
    # but no visible response", which makes debugging silently-thinking
    # models impossible. Default empty string for non-reasoning models.
    reasoning_content: str = ""


@dataclass
class ModelSpec:
    """Specification for a model including cost rates and context window limits."""
    provider: str  # "deepseek", "anthropic", "openai", "google", "moonshot", "ollama"
    model_id: str
    context_window: int  # maximum tokens the model accepts
    input_cost_per_1m: float  # cost per 1M input tokens in USD
    output_cost_per_1m: float  # cost per 1M output tokens in USD
    cached_input_cost_per_1m: float = 0.0  # cache READ discount (Anthropic, OpenAI, DeepSeek)
    cache_creation_cost_per_1m: float = 0.0  # cache WRITE surcharge (Anthropic only; ~1.25× input)
    api_base_url: str = ""
    api_key: str = ""  # Optional: API key stored in config (env var takes precedence)
    supports_thinking: bool = False
    # Reasoning-by-default models (DeepSeek v4/R1 family) emit chain-of-thought
    # even when the role does NOT ask for thinking, consuming the whole
    # max_tokens output budget on reasoning and returning finish_reason=length
    # with EMPTY content/tool_calls (lumina 01a00fdc: 135k reasoning chars, 0
    # content, every patch fell over to the fallback). When true, the
    # OpenAI-compat payload builder explicitly sends ``thinking={"type":
    # "disabled"}`` for non-thinking roles (patching/repair/reviewers) so the
    # full budget goes to the patch/tool-call instead of reasoning. Distinct
    # from ``supports_thinking`` so enabling the suppression for a model does
    # NOT change its thinking-ON (planning) behaviour.
    suppress_reasoning_when_off: bool = False
    # Wire quirk: this model 400s when a thinking-mode request also carries
    # a COMPELLING tool_choice (a named tool, or "required"). Only "auto" or
    # omission is accepted alongside thinking. Verified on deepseek-v4-pro
    # 2026-09-13: {"message": "Thinking mode does not support this
    # tool_choice"}. When true the gateway downgrades a compelled choice to
    # "auto" instead of letting the request hard-fail. Distinct from
    # ``supports_tools`` — the tools array itself is fine in thinking mode,
    # it is only the compulsion that is refused.
    thinking_rejects_forced_tool_choice: bool = False
    supports_cache: bool = False
    # B6 capability flag — true for models that accept native function/tool
    # calling on their wire format. Anthropic 3.x+/4.x all support it;
    # OpenAI gpt-4+/o-series support it; DeepSeek v3+ supports it; Ollama
    # is per-model (llama 3.1+, qwen 2.5+, mistral nemo). When false, the
    # gateway refuses to attach PATCH_TOOLS to this model and the patching
    # path falls back to the text DSL automatically.
    supports_tools: bool = False
    # Anthropic API version header. Default is the documented stable; users
    # can override per-model via .harness_config.json when newer features
    # need a different version.
    anthropic_version: str = "2023-06-01"
    # Default thinking budget in tokens when the role asks for thinking and
    # the model supports it. Anthropic requires this to be < max_tokens.
    thinking_budget_tokens: int = 8000
    # Some models reject any sampling temperature but one fixed value and
    # 400 on everything else (e.g. Moonshot's Kimi K3 / kimi-latest only
    # accept temperature=1). When set, the OpenAI-compat payload builder
    # overrides the caller's temperature with this value instead of passing
    # it through. None (default) means honor the caller's temperature.
    fixed_temperature: Optional[float] = None

    # ---- Time-of-day pricing -------------------------------------------
    # Some providers bill the SAME tokens at different rates depending on
    # when the request lands. DeepSeek publishes peak and off-peak columns
    # for every model: off-peak is half of peak, and peak is 01:00-04:00
    # and 06:00-10:00 UTC, Monday-Friday. The rate fields above are the
    # PEAK (undiscounted) rates; outside the peak windows every one of them
    # is multiplied by ``off_peak_multiplier``.
    #
    # Modelling this is not an optimisation. The harness ran for weeks with
    # a single flat rate per model and underpriced every call; the runs that
    # happened to straddle a peak window were underpriced by a further 2x on
    # top of that. A machine in IST (UTC+5:30) sees the peak windows land at
    # 06:30-09:30 and 11:30-15:30 local, i.e. squarely across a working day,
    # so "it is probably off-peak" is not a safe default anywhere.
    #
    # Defaults are deliberately inert: multiplier 1.0 and no windows means
    # flat pricing, which is correct for every provider that has no peak
    # concept (Anthropic, OpenAI, Google, Moonshot, local).
    off_peak_multiplier: float = 1.0
    #: Peak windows as ``"HH:MM-HH:MM"`` strings in **UTC**. A window whose
    #: end is <= its start wraps past midnight. Empty means no peak concept.
    peak_windows_utc: tuple[str, ...] = ()
    #: Weekday indices (Monday=0 ... Sunday=6) on which the peak windows
    #: apply. DeepSeek's peak hours are weekdays only; weekends bill at the
    #: off-peak rate around the clock.
    peak_weekdays: tuple[int, ...] = (0, 1, 2, 3, 4)

    def is_peak(self, when: Optional[_dt.datetime] = None) -> bool:
        """Is ``when`` inside a peak-rate window for this model?

        ``when`` is interpreted in UTC; a naive datetime is ASSUMED to be
        UTC rather than silently read as local time, because a 5.5-hour
        timezone offset is exactly large enough to move a call from one
        rate column to the other. Callers pass the request's start time,
        not the response's: a 200-second planning call that begins off-peak
        is billed off-peak.

        A model with no declared windows is never peak, so flat-priced
        models take the ``off_peak_multiplier`` of 1.0 and are unaffected.
        """
        if not self.peak_windows_utc:
            return False
        if when is None:
            when = _dt.datetime.now(_dt.UTC)
        elif when.tzinfo is None:
            when = when.replace(tzinfo=_dt.UTC)
        else:
            when = when.astimezone(_dt.UTC)
        if self.peak_weekdays and when.weekday() not in self.peak_weekdays:
            return False
        minutes = when.hour * 60 + when.minute
        for window in self.peak_windows_utc:
            try:
                start_s, end_s = str(window).split("-", 1)
                sh, sm = (int(x) for x in start_s.strip().split(":", 1))
                eh, em = (int(x) for x in end_s.strip().split(":", 1))
            except (ValueError, AttributeError):
                logger.warning(
                    "[gateway] Ignoring malformed peak window %r on %s "
                    "(expected 'HH:MM-HH:MM' in UTC).", window, self.model_id,
                )
                continue
            start, end = sh * 60 + sm, eh * 60 + em
            if start < end:
                if start <= minutes < end:
                    return True
            elif start > end:  # wraps past midnight
                if minutes >= start or minutes < end:
                    return True
        return False

    def rates_at(self, when: Optional[_dt.datetime] = None) -> "_Rates":
        """The four per-1M rates in effect at ``when``.

        Returns the declared (peak) rates inside a peak window and those
        rates scaled by ``off_peak_multiplier`` outside one. Every cost
        calculation goes through here so a model cannot be priced by one
        path and estimated by another.
        """
        factor = 1.0 if self.is_peak(when) else max(0.0, self.off_peak_multiplier)
        creation = (
            self.cache_creation_cost_per_1m
            if self.cache_creation_cost_per_1m > 0
            else self.input_cost_per_1m * 1.25
        )
        return _Rates(
            input_per_1m=self.input_cost_per_1m * factor,
            cached_input_per_1m=self.cached_input_cost_per_1m * factor,
            cache_creation_per_1m=creation * factor,
            output_per_1m=self.output_cost_per_1m * factor,
            is_peak=factor == 1.0 and bool(self.peak_windows_utc),
        )


@dataclass(frozen=True)
class _Rates:
    """The per-1M rates resolved for one instant, in USD."""
    input_per_1m: float
    cached_input_per_1m: float
    cache_creation_per_1m: float
    output_per_1m: float
    is_peak: bool = False

    def price(self, usage: "TokenUsage") -> float:
        """Price a usage record whose fields follow the canonical partition."""
        return (
            (usage.input_tokens / 1_000_000.0) * self.input_per_1m
            + (usage.cached_tokens / 1_000_000.0) * self.cached_input_per_1m
            + (usage.cache_creation_tokens / 1_000_000.0) * self.cache_creation_per_1m
            + (usage.output_tokens / 1_000_000.0) * self.output_per_1m
        )


def _coerce_peak_windows(value: Any) -> tuple[str, ...]:
    """JSON gives a list of strings; ModelSpec wants an immutable tuple."""
    if not value:
        return ()
    if isinstance(value, str):
        value = [value]
    return tuple(str(v) for v in value if str(v).strip())


def _coerce_peak_weekdays(value: Any) -> tuple[int, ...]:
    """Weekday indices, Monday=0. Absent means DeepSeek's Mon-Fri default.

    An explicitly empty list is honoured as "no weekday restriction applies"
    -- i.e. the windows never match -- rather than being silently replaced by
    the default, so a catalogue can switch peak pricing off per model without
    having to also blank the windows.
    """
    if value is None:
        return (0, 1, 2, 3, 4)
    if isinstance(value, int):
        value = [value]
    out: list[int] = []
    for v in value:
        try:
            iv = int(v)
        except (TypeError, ValueError):
            continue
        if 0 <= iv <= 6:
            out.append(iv)
    return tuple(out)


# Model registry — populated from model_prices.json at import time, then
# overridden by user .harness_config.json 'models' entries, then by
# explicit register_model() calls. This gives a sensible price catalogue
# out-of-the-box while letting users override without editing source.
_MODEL_REGISTRY: dict[str, ModelSpec] = {}

# Path of the shipped price catalogue — installed alongside this module.
_PRICES_JSON_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_prices.json")


def load_model_prices(prices_path: Optional[str] = None, override: bool = False) -> int:
    """
    Load model specifications from a price-catalogue JSON file into the
    model registry.

    Called automatically at module import with the shipped
    ``harness/model_prices.json``. Can be called again with a custom path
    to load user-defined overrides or an updated price snapshot.

    Args:
        prices_path: Path to the JSON catalogue. Defaults to the shipped
                     ``harness/model_prices.json``.
        override:    If True, overwrite any existing registry entry for a
                     model key. If False (default), existing entries win —
                     this means a user's .harness_config.json entry always
                     takes precedence over the shipped catalogue.

    Returns:
        Number of models successfully loaded.
    """
    path = prices_path or _PRICES_JSON_PATH
    if not os.path.isfile(path):
        logger.debug("[gateway] Model prices file not found at %s; skipping.", path)
        return 0
    try:
        import json as _json
        with open(path, "r", encoding="utf-8") as f:
            raw: dict[str, Any] = _json.load(f)
    except (OSError, ValueError) as exc:
        logger.warning("[gateway] Could not load model prices from %s: %s", path, exc)
        return 0

    count = 0
    for model_key, spec_dict in raw.items():
        if model_key.startswith("_"):
            continue  # skip comment/metadata keys
        if not isinstance(spec_dict, dict):
            continue
        if not override and model_key in _MODEL_REGISTRY:
            continue  # user config already registered this key — don't clobber
        try:
            spec = ModelSpec(
                provider=spec_dict.get("provider", model_key.split(":")[0] if ":" in model_key else "unknown"),
                model_id=spec_dict.get("model_id", model_key),
                context_window=int(spec_dict.get("context_window", 131072)),
                input_cost_per_1m=float(spec_dict.get("input_cost_per_1m", 0.0)),
                output_cost_per_1m=float(spec_dict.get("output_cost_per_1m", 0.0)),
                cached_input_cost_per_1m=float(spec_dict.get("cached_input_cost_per_1m", 0.0)),
                cache_creation_cost_per_1m=float(spec_dict.get("cache_creation_cost_per_1m", 0.0)),
                off_peak_multiplier=float(spec_dict.get("off_peak_multiplier", 1.0)),
                peak_windows_utc=_coerce_peak_windows(spec_dict.get("peak_windows_utc")),
                peak_weekdays=_coerce_peak_weekdays(spec_dict.get("peak_weekdays")),
                api_base_url=spec_dict.get("api_base_url", ""),
                api_key=spec_dict.get("api_key", ""),
                supports_thinking=bool(spec_dict.get("supports_thinking", False)),
                suppress_reasoning_when_off=bool(spec_dict.get("suppress_reasoning_when_off", False)),
                thinking_rejects_forced_tool_choice=bool(
                    spec_dict.get("thinking_rejects_forced_tool_choice", False)
                ),
                supports_cache=bool(spec_dict.get("supports_cache", False)),
                supports_tools=bool(spec_dict.get("supports_tools", False)),
                anthropic_version=spec_dict.get("anthropic_version", "2023-06-01"),
                thinking_budget_tokens=int(spec_dict.get("thinking_budget_tokens", 8000)),
                fixed_temperature=(
                    float(spec_dict["fixed_temperature"])
                    if spec_dict.get("fixed_temperature") is not None
                    else None
                ),
            )
            _MODEL_REGISTRY[model_key] = spec
            count += 1
        except Exception as exc:  # noqa: BLE001
            logger.warning("[gateway] Skipping malformed entry '%s' in %s: %s", model_key, path, exc)

    if count:
        logger.debug("[gateway] Loaded %d model(s) from %s.", count, path)
    return count


def get_model_spec(model_key: str) -> Optional[ModelSpec]:
    """
    Look up a model specification by its canonical key.

    Returns None if the model is not registered. The registry is pre-seeded
    with the shipped ``harness/model_prices.json`` catalogue; additional
    models can be registered via .harness_config.json or register_model().
    """
    return _MODEL_REGISTRY.get(model_key)


#: Role name → the ``model_routing`` key :meth:`Gateway.select_model`
#: consults for it. Mirrors that method's dispatch table; a role absent
#: here falls back to ``patching_primary``, exactly as it does there.
_ROLE_PRIMARY_KEY: dict[str, str] = {
    "planning": "planning_primary",
    "patching": "patching_primary",
    "repair": "repair_primary",
    "judgment": "repair_primary",
    "doc_reviewer": "doc_reviewer_primary",
    "code_reviewer": "code_reviewer_primary",
    "decomposition": "decomposition_primary",
    "decomposition_reviewer": "decomposition_reviewer_primary",
}


def model_supports_tools(
    model_key: str, config_dict: Optional[dict[str, Any]] = None,
) -> bool:
    """Does ``model_key`` accept a native tools array?

    Config wins over the bundled catalogue, because an operator entry in
    ``models`` overrides ``model_prices.json`` at registry load. A key
    missing from BOTH is False: :class:`ModelSpec` parses an absent
    ``supports_tools`` as False (see the constructor above), and a prompt
    that assumed otherwise would promise tools the dispatch then strips.
    """
    key = (model_key or "").strip()
    if not key:
        return False
    models = ((config_dict or {}).get("models") or {})
    if isinstance(models, dict):
        entry = models.get(key)
        if isinstance(entry, dict):
            return bool(entry.get("supports_tools", False))
    spec = _MODEL_REGISTRY.get(key)
    return bool(spec.supports_tools) if spec is not None else False


def can_roles_call_tools(
    config_dict: Optional[dict[str, Any]], role_names: Sequence[str],
) -> bool:
    """Would ``dispatch`` actually send a tools array for every one of
    ``role_names``?

    SINGLE SOURCE OF TRUTH for a question two layers need to agree on.
    ``dispatch`` sends tools only when ``use_structured_tools`` AND the
    routed model's ``supports_tools`` both hold, and silently strips the
    array otherwise. The system prompt must pick its patch dialect from
    the SAME answer: since it teaches exactly one dialect, a prompt that
    says "call the tools" while dispatch strips them leaves the model with
    no way to emit a change at all.

    Duplicating the rule in graph.py is what produced that mismatch in the
    first place — and the duplicate missed two routing paths this function
    covers: ``force_local_only`` (select_model short-circuits to the local
    Ollama key, which may well be tool-less) and the ``*_fallback`` models
    dispatched on a primary's empty-content exhaustion.

    The budget-triggered local fallback (``force_local_below_usd``) is NOT
    covered and cannot be: it fires mid-run on a prompt that was anchored
    long before. ``dispatch`` logs a warning when it strips tools, which is
    the only signal available for that case.
    """
    cfg = config_dict or {}
    patcher_cfg = cfg.get("patcher") or {}
    if isinstance(patcher_cfg, dict) and not patcher_cfg.get(
        "use_structured_tools", True
    ):
        return False

    routing = cfg.get("model_routing") or {}
    if not isinstance(routing, dict):
        routing = {}

    # select_model short-circuits every role to the local model here.
    if bool(routing.get("force_local_only", False)):
        return model_supports_tools(
            str(routing.get("ollama_local_model") or ""), cfg,
        )

    for role in role_names:
        primary_key = _ROLE_PRIMARY_KEY.get(str(role), "patching_primary")
        candidates = [routing.get(primary_key)]
        # The fallback is dispatched on the primary's empty-content
        # exhaustion, so it needs a usable dialect too.
        fallback_key = primary_key.replace("_primary", "_fallback")
        if fallback_key != primary_key:
            candidates.append(routing.get(fallback_key))
        for key in candidates:
            if not key:
                continue
            if not model_supports_tools(str(key), cfg):
                logger.warning(
                    "[gateway] %s routes to %s, which does not accept a "
                    "tools array — dispatch will strip it. Callers that "
                    "pick a patch dialect must use the text DSL.",
                    role, key,
                )
                return False
    return True


def register_model(model_key: str, spec: ModelSpec) -> None:
    """
    Register a model specification in the global registry.

    Args:
        model_key: Canonical key (e.g., 'openai:gpt-4o', 'anthropic:claude-sonnet-4').
        spec: The ModelSpec with provider details, costs, and context window.
    """
    _MODEL_REGISTRY[model_key] = spec
    logger.info("[gateway] Registered model '%s' (provider=%s, ctx=%d).", model_key, spec.provider, spec.context_window)


# ---------------------------------------------------------------------------
# Auto-seed the registry from the shipped price catalogue at import time.
# This is a lightweight file read (~2ms). It runs before any user config
# is loaded; register_models_from_config() called later will override these
# defaults since it calls register_model() which always wins.
# ---------------------------------------------------------------------------
load_model_prices()


def register_models_from_config(config_dict: dict[str, Any]) -> int:
    """
    Batch-register models from a .harness_config.json 'models' section.

    Expected config format:
        {
          "models": {
            "openai:gpt-4o": {
              "provider": "openai",
              "model_id": "gpt-4o",
              "context_window": 128000,
              "input_cost_per_1m": 2.50,
              "output_cost_per_1m": 10.00,
              "cached_input_cost_per_1m": 1.25,
              "api_base_url": "https://api.openai.com/v1"
            }
          }
        }

    Args:
        config_dict: Parsed config dictionary from .harness_config.json.

    Returns:
        Number of models registered.
    """
    models_section = config_dict.get("models", {})
    count = 0
    for model_key, spec_dict in models_section.items():
        if not isinstance(spec_dict, dict):
            logger.warning("[gateway] Skipping invalid model spec for '%s': not a dict.", model_key)
            continue
        try:
            # Merge over the catalogue baseline if it exists, so users only
            # need to specify the keys they want to override (e.g. api_key).
            baseline = _MODEL_REGISTRY.get(model_key)
            merged: dict[str, Any] = {}
            if baseline is not None:
                merged.update({
                    "provider": baseline.provider,
                    "model_id": baseline.model_id,
                    "context_window": baseline.context_window,
                    "input_cost_per_1m": baseline.input_cost_per_1m,
                    "output_cost_per_1m": baseline.output_cost_per_1m,
                    "cached_input_cost_per_1m": baseline.cached_input_cost_per_1m,
                    "cache_creation_cost_per_1m": baseline.cache_creation_cost_per_1m,
                    "off_peak_multiplier": baseline.off_peak_multiplier,
                    "peak_windows_utc": baseline.peak_windows_utc,
                    "peak_weekdays": baseline.peak_weekdays,
                    "api_base_url": baseline.api_base_url,
                    "api_key": baseline.api_key,
                    "supports_thinking": baseline.supports_thinking,
                    "suppress_reasoning_when_off": baseline.suppress_reasoning_when_off,
                    "thinking_rejects_forced_tool_choice": baseline.thinking_rejects_forced_tool_choice,
                    "supports_cache": baseline.supports_cache,
                    "supports_tools": baseline.supports_tools,
                    "anthropic_version": baseline.anthropic_version,
                    "thinking_budget_tokens": baseline.thinking_budget_tokens,
                    "fixed_temperature": baseline.fixed_temperature,
                })
            merged.update(spec_dict)  # user config wins over catalogue baseline

            spec = ModelSpec(
                provider=merged.get("provider", model_key.split(":")[0] if ":" in model_key else "unknown"),
                model_id=merged.get("model_id", model_key),
                context_window=int(merged.get("context_window", 131072)),
                input_cost_per_1m=float(merged.get("input_cost_per_1m", 0.0)),
                output_cost_per_1m=float(merged.get("output_cost_per_1m", 0.0)),
                cached_input_cost_per_1m=float(merged.get("cached_input_cost_per_1m", 0.0)),
                cache_creation_cost_per_1m=float(merged.get("cache_creation_cost_per_1m", 0.0)),
                off_peak_multiplier=float(merged.get("off_peak_multiplier", 1.0)),
                peak_windows_utc=_coerce_peak_windows(merged.get("peak_windows_utc")),
                peak_weekdays=_coerce_peak_weekdays(merged.get("peak_weekdays")),
                api_base_url=merged.get("api_base_url", ""),
                api_key=merged.get("api_key", ""),
                supports_thinking=bool(merged.get("supports_thinking", False)),
                suppress_reasoning_when_off=bool(merged.get("suppress_reasoning_when_off", False)),
                thinking_rejects_forced_tool_choice=bool(
                    merged.get("thinking_rejects_forced_tool_choice", False)
                ),
                supports_cache=bool(merged.get("supports_cache", False)),
                supports_tools=bool(merged.get("supports_tools", False)),
                anthropic_version=merged.get("anthropic_version", "2023-06-01"),
                thinking_budget_tokens=int(merged.get("thinking_budget_tokens", 8000)),
                fixed_temperature=(
                    float(merged["fixed_temperature"])
                    if merged.get("fixed_temperature") is not None
                    else None
                ),
            )
            register_model(model_key, spec)
            count += 1
        except Exception as exc:
            logger.warning("[gateway] Failed to register model '%s': %s", model_key, exc)
    if count > 0:
        logger.info("[gateway] Registered %d model(s) from config.", count)
    return count


# ---------------------------------------------------------------------------
# 2. BaseLLM Abstract Interface
# ---------------------------------------------------------------------------

class BaseLLM(ABC):
    """
    Abstract base for all LLM provider clients.

    Each provider (DeepSeek, Anthropic, OpenAI, Ollama) implements:
        - chat_completion(messages, **kwargs) → LLMResponse
        - extract_usage(raw_response) → TokenUsage
        - compute_cost(usage) → float
    """

    def __init__(
        self,
        spec: ModelSpec,
        api_key: Optional[str] = None,
        ssl_verify: Union[bool, str] = True,
    ):
        self.spec = spec
        # Resolution order: explicit arg → env var → config file → empty
        self.api_key = api_key or os.environ.get(f"{spec.provider.upper()}_API_KEY", "") or spec.api_key
        self.ssl_verify = ssl_verify
        self._client: Optional[httpx.AsyncClient] = None

    @property
    def provider_name(self) -> str:
        return self.spec.provider

    @property
    def model_name(self) -> str:
        return self.spec.model_id

    async def _get_client(self) -> httpx.AsyncClient:
        """Lazily create and reuse an httpx AsyncClient."""
        if self._client is None:
            self._client = httpx.AsyncClient(
                base_url=self.spec.api_base_url,
                timeout=httpx.Timeout(300.0, connect=10.0),
                headers=self._build_headers(),
                verify=self.ssl_verify,
            )
        return self._client

    @staticmethod
    def _post_timeout(kwargs: dict[str, Any]) -> Any:
        """Per-call HTTP timeout for a chat_completion request. The gateway
        passes a resolved ``httpx.Timeout`` via ``request_timeout`` (per-role,
        config-controlled — see Gateway._request_timeout_for). When absent
        (e.g. a provider used directly in a test), fall back to the client's
        configured default rather than ``None`` (which httpx reads as 'no
        timeout')."""
        rt = kwargs.get("request_timeout")
        return rt if rt is not None else httpx.USE_CLIENT_DEFAULT

    def _build_headers(self) -> dict[str, str]:
        """Construct provider-specific HTTP headers."""
        headers: dict[str, str] = {
            "Content-Type": "application/json",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    async def close(self) -> None:
        """Release the HTTP client."""
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    @abstractmethod
    async def chat_completion(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 4096,
        thinking: bool = False,
        tools: Optional[list[dict[str, Any]]] = None,
        tool_choice: Optional[str] = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """Send a chat completion request and return a standardized response.

        ``tools`` is the canonical ``[{name, description, input_schema}, ...]``
        list from :mod:`harness.tool_schemas`. Providers translate it to their
        native wire format (Anthropic raw, OpenAI ``[{type: function, function:
        {...}}]``) and populate ``LLMResponse.tool_calls`` with parsed
        ``{name, input, id}`` dicts when the model emits tool-use blocks.
        ``None`` (default) keeps the legacy text-DSL behaviour.
        """
        ...

    @abstractmethod
    def extract_usage(self, raw_response: dict[str, Any]) -> TokenUsage:
        """Parse token usage metadata from the provider's raw response JSON."""
        ...

    @abstractmethod
    def compute_cost(
        self, usage: TokenUsage, *, at: Optional[_dt.datetime] = None
    ) -> float:
        """Compute USD cost from token counts and the rates in effect at ``at``.

        ``at`` is the instant the request was SENT, in UTC. It matters for
        providers with peak/off-peak columns: a call that begins off-peak is
        billed off-peak even if it returns an hour later, and a planning call
        here can run for 200+ seconds. ``None`` means "now", which is right
        for a response being priced the moment it arrives and wrong only for
        a replay, so callers that have the real start time pass it.
        """
        ...


class ProviderEmbeddedError(RuntimeError):
    """Raised when a provider returns HTTP 200 but the JSON body
    carries a structured error object (Azure OpenAI quota path,
    intermediate proxies, some self-hosted servers). Audit §4.7."""

    def __init__(self, message: str, *, payload: dict[str, Any] | None = None):
        super().__init__(message)
        self.payload = payload or {}


class HarnessConfigError(BaseException):
    """Fatal configuration error — must NOT be caught by node-level
    ``except Exception`` blocks.

    Inherits from ``BaseException`` (like ``KeyboardInterrupt`` and
    ``SystemExit``) so it bypasses the catch-all ``except Exception``
    handlers scattered across ``graph.py`` nodes. Those handlers
    intentionally swallow errors to keep the graph moving through
    transient failures — but a config error (unregistered provider,
    unknown model) will fail identically on every retry and every next
    story. Left uncaught, the outer runner terminates the run with a
    clean traceback the operator can act on instead of watching the
    story_loop burn through the batch producing zero patches.

    Origin: 2026-07-09 incident where ``provider: "google"`` in
    config.json (no GoogleProvider registered) caused patching_node to
    swallow the ValueError from ``create_provider`` and story_loop_node
    to churn through STORY-002/003/004 emitting the same traceback.
    """


def _parse_json_response(response: Any) -> dict[str, Any]:
    """
    Parse a JSON response body, converting JSONDecodeError into a
    synthesised HTTP 502 so retry_with_backoff treats it as a retryable
    server error rather than letting a real 200 + malformed body
    propagate as a non-retryable error. Audit §4.3.
    """
    try:
        return response.json()
    except Exception as exc:
        # Forge a 502 (Bad Gateway) so the existing 5xx retry path
        # picks this up — a transient proxy error page mid-stream
        # used to escape as a non-retryable 200 (audit §4.3).
        try:
            response.status_code = 502
        except Exception:  # noqa: BLE001 — best-effort
            pass
        raise httpx.HTTPStatusError(
            f"Malformed JSON in response body: {exc}",
            request=response.request,
            response=response,
        ) from exc


def _check_provider_embedded_error(data: Any) -> None:
    """Inspect a parsed provider response and raise ProviderEmbeddedError
    if the body carries an ``{"error": {...}}`` envelope despite a
    200-OK status. Audit §4.7."""
    if not isinstance(data, dict):
        return
    err = data.get("error")
    if not isinstance(err, dict):
        return
    msg = str(err.get("message") or err.get("type") or "provider error")
    raise ProviderEmbeddedError(msg, payload=err)


# Placeholder substituted for an otherwise-empty message body. Strict
# OpenAI-compat backends (Moonshot: "the message at position N with role
# 'user' must not be empty") 400 on empty content that DeepSeek/OpenAI
# silently accept; a single space keeps the turn well-formed without
# injecting misleading text. The real defence is not emitting empty turns
# (see create_initial_state), but this guard stops a stray one aborting a run.
_EMPTY_CONTENT_PLACEHOLDER = " "


def _ensure_nonempty_message_content(
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Replace empty message content with a placeholder for strict
    OpenAI-compat backends.

    Only messages that carry no ``tool_calls`` and are not ``role=tool``
    are eligible — an assistant turn with ``tool_calls`` legitimately
    carries ``content=None`` (see _normalize_messages_for_openai_tools),
    and a ``role=tool`` result always has content. "Empty" means None, a
    blank/whitespace string, or an empty list; non-empty content of any
    shape passes through untouched.
    """
    out: list[dict[str, Any]] = []
    for msg in messages:
        if msg.get("tool_calls") or msg.get("role") == "tool":
            out.append(msg)
            continue
        content = msg.get("content")
        empty = (
            content is None
            or (isinstance(content, str) and not content.strip())
            or (isinstance(content, list) and len(content) == 0)
        )
        if empty:
            out.append({**msg, "content": _EMPTY_CONTENT_PLACEHOLDER})
        else:
            out.append(msg)
    return out


_COMPACTED_RESULT = (
    "[No result was recorded for this call — the conversation history was "
    "compacted before this turn.]"
)


def _heal_tool_pairing(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Enforce the provider invariant on the canonical (Anthropic-style) history:
    every assistant ``tool_use`` is answered by a ``tool_result`` in the NEXT
    message, and every ``tool_result`` answers a ``tool_use`` in the message
    before it.

    Providers reject a violation outright (DeepSeek: HTTP 400 "An assistant
    message with 'tool_calls' must be followed by tool messages…"), and the 400
    is classified as a configuration error, so one stranded tool call ends the
    run. lumina 01a22ceb died this way: ``apply_memory_cleanse`` kept the last
    assistant turn (its tool calls) and dropped the results that followed it.

    The source is fixed where history is compacted; this is the boundary guard
    that makes the invariant true for every caller and for histories already
    sitting in a checkpoint. Unanswered calls get an explicit placeholder
    result; results with no matching call are dropped. Idempotent, and returns
    the input list unchanged when it is already well-formed.
    """
    n = len(messages)
    synth_for: dict[int, list[dict[str, Any]]] = {}
    answered_ok: dict[int, set[str]] = {}
    for i, msg in enumerate(messages):
        content = msg.get("content")
        if msg.get("role") != "assistant" or not isinstance(content, list):
            continue
        ids = [
            str(b.get("id", "")) for b in content
            if isinstance(b, dict) and b.get("type") == "tool_use"
        ]
        if not ids:
            continue
        have: set[str] = set()
        nxt = messages[i + 1] if i + 1 < n else None
        if nxt and nxt.get("role") == "user" and isinstance(nxt.get("content"), list):
            have = {
                str(b.get("tool_use_id", "")) for b in nxt["content"]
                if isinstance(b, dict) and b.get("type") == "tool_result"
            }
        answered_ok[i + 1] = set(ids)
        missing = [t for t in ids if t not in have]
        if missing:
            synth_for[i + 1] = [
                {"type": "tool_result", "tool_use_id": t, "content": _COMPACTED_RESULT}
                for t in missing
            ]

    changed = bool(synth_for)
    out: list[dict[str, Any]] = []
    for i, msg in enumerate(messages):
        content = msg.get("content")
        is_results = (
            msg.get("role") == "user" and isinstance(content, list)
            and any(isinstance(b, dict) and b.get("type") == "tool_result" for b in content)
        )
        if is_results:
            allowed = answered_ok.get(i, set())
            kept = [
                b for b in content
                if not (isinstance(b, dict) and b.get("type") == "tool_result"
                        and str(b.get("tool_use_id", "")) not in allowed)
            ]
            if len(kept) != len(content):
                changed = True
                content = kept
            if i in synth_for:
                content = [*synth_for[i], *content]
            if not content:
                continue
            out.append({**msg, "content": content} if content is not msg.get("content") else msg)
            continue
        if i in synth_for:
            out.append({"role": "user", "content": list(synth_for[i])})
        out.append(msg)
    if n in synth_for:  # the history ends on an assistant turn with unanswered calls
        out.append({"role": "user", "content": list(synth_for[n])})
    return out if changed else messages


def _normalize_messages_for_openai_tools(
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Translate Anthropic-style typed-block tool turns into OpenAI's
    ``role=tool`` / ``tool_calls`` shape.

    The harness uses Anthropic's typed-block representation
    (``content=[{"type": "tool_use", ...}]`` for the assistant turn,
    ``content=[{"type": "tool_result", "tool_use_id": ..., "content":
    ...}]`` for the follow-up user turn) as the *canonical* in-memory
    format. OpenAI / DeepSeek / Ollama OpenAI-compat want a different
    shape; this helper converts at the provider boundary so the
    canonical format stays one thing.

    Pass-through for any message that doesn't contain tool blocks —
    plain text messages survive unchanged.
    """
    out: list[dict[str, Any]] = []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if isinstance(content, list):
            if role == "assistant":
                text_parts: list[str] = []
                tool_calls: list[dict[str, Any]] = []
                for block in content:
                    if not isinstance(block, dict):
                        continue
                    btype = block.get("type")
                    if btype == "text":
                        text_parts.append(block.get("text", ""))
                    elif btype == "tool_use":
                        try:
                            args = json.dumps(block.get("input") or {})
                        except (TypeError, ValueError):
                            args = "{}"
                        tool_calls.append({
                            "id": block.get("id", ""),
                            "type": "function",
                            "function": {
                                "name": block.get("name", ""),
                                "arguments": args,
                            },
                        })
                if tool_calls:
                    msg_out: dict[str, Any] = {
                        "role": "assistant",
                        "content": ("\n".join(text_parts) or None),
                        "tool_calls": tool_calls,
                    }
                    # DeepSeek thinking mode requires the reasoning it produced
                    # on this assistant turn to be echoed back on the wire, or
                    # the next multi-turn request 400s. Only present when a
                    # reasoning provider produced it (carried by
                    # _build_assistant_tool_turn), so this is a no-op for plain
                    # OpenAI / Ollama tool turns.
                    reasoning = msg.get("reasoning_content")
                    if reasoning:
                        msg_out["reasoning_content"] = reasoning
                    out.append(msg_out)
                    continue
            elif role == "user":
                # Tool results land as one message per result with
                # role=tool in OpenAI's shape. Interleave any text blocks
                # as a follow-up user message so narration survives.
                tool_results: list[tuple[str, str]] = []
                trailing_text: list[str] = []
                for block in content:
                    if not isinstance(block, dict):
                        continue
                    btype = block.get("type")
                    if btype == "tool_result":
                        tr_content = block.get("content", "")
                        if isinstance(tr_content, list):
                            # Nested content blocks → flatten to text.
                            tr_content = "\n".join(
                                str(b.get("text", "")) for b in tr_content
                                if isinstance(b, dict) and b.get("type") == "text"
                            )
                        tool_results.append((
                            str(block.get("tool_use_id", "")),
                            str(tr_content),
                        ))
                    elif btype == "text":
                        trailing_text.append(str(block.get("text", "")))
                if tool_results:
                    for tool_use_id, tr_content in tool_results:
                        out.append({
                            "role": "tool",
                            "tool_call_id": tool_use_id,
                            "content": tr_content,
                        })
                    if trailing_text:
                        out.append({
                            "role": "user",
                            "content": "\n".join(trailing_text),
                        })
                    continue
        out.append(msg)
    return out


def _flatten_tool_turns_for_plain_dispatch(
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Render typed tool blocks as plain text for dispatches that declare
    NO tools.

    The native tool loop persists its turns into state in the canonical
    Anthropic block shape (assistant ``tool_use`` blocks, user
    ``tool_result`` blocks). Nodes that dispatch WITHOUT tools —
    test_generation, doc/code review, discovery — inherit that history
    verbatim, and the providers' block translation only runs on the
    ``tools`` path, so the raw blocks used to ship to the wire.
    DeepSeek's strict deserializer then 400s the whole request
    (``unknown variant `tool_use`, expected `text```) and the gateway's
    4xx handling aborts the run — lumina session 019f6e13: 18 clean
    tool-loop dispatches, then test_generation_node inherited the
    history and died on its first call.

    Emitting OpenAI ``tool_calls`` / ``role: "tool"`` messages without a
    ``tools`` field is not safe either (strict backends reject the
    orphan shape), so for a tool-less dispatch the tool exchange is
    rendered as TEXT — it is inert context there, not an active
    exchange. Roles are preserved; messages without typed blocks pass
    through untouched.

    Anti-mimicry: the rendering is deliberately narrative ("(history:
    …)") and the FIRST flattened message carries an explicit note that
    the notation is a read-only record, not a tool interface. The first
    rendering used an imperative "[called tool X with arguments: …]"
    shape — and the very next tool-less dispatcher (test_generation,
    lumina session 019f7109) saw it in the inherited history, adopted it
    as a tool syntax, and wrote three consecutive responses in it — one
    containing a complete, valid test file the parser silently ignored —
    straight into the zero-emit HITL. Models imitate whatever format
    appears in context; the note is the defense, the narrative shape
    just lowers the temptation.
    """
    out: list[dict[str, Any]] = []
    note_pending = True
    for msg in messages:
        content = msg.get("content", "")
        if not isinstance(content, list):
            out.append(msg)
            continue
        parts: list[str] = []
        saw_tool_block = False
        for block in content:
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype == "text":
                parts.append(str(block.get("text", "")))
            elif btype == "tool_use":
                saw_tool_block = True
                try:
                    args = json.dumps(block.get("input") or {})
                except (TypeError, ValueError):
                    args = "{}"
                parts.append(
                    f"(history: invoked {block.get('name', '?')} with "
                    f"{args[:2000]} — already executed)"
                )
            elif btype == "tool_result":
                saw_tool_block = True
                tr_content = block.get("content", "")
                if isinstance(tr_content, list):
                    tr_content = "\n".join(
                        str(b.get("text", "")) for b in tr_content
                        if isinstance(b, dict) and b.get("type") == "text"
                    )
                parts.append(f"(history: that call returned)\n{tr_content}")
        if saw_tool_block:
            if note_pending:
                parts.insert(0, _FLATTEN_HISTORY_NOTE)
                note_pending = False
            out.append({**msg, "content": "\n".join(parts)})
        else:
            out.append(msg)
    return out


# Prepended once, to the first flattened message of a tool-less dispatch.
# See _flatten_tool_turns_for_plain_dispatch's anti-mimicry rationale.
_FLATTEN_HISTORY_NOTE = (
    "[NOTE: \"(history: ...)\" lines in this conversation are a read-only "
    "record of tool activity from an earlier phase — already executed. "
    "That notation is NOT a tool interface: responses written in it (or "
    "in any bracketed tool-call form) are ignored entirely. Respond only "
    "in the output format your instructions specify.]"
)


def _extract_openai_compat_reasoning(message: dict[str, Any]) -> str:
    """Pull a reasoning-model's hidden chain-of-thought out of an
    OpenAI-compat chat-completions response message.

    Different reasoning models surface CoT under different keys on the
    same wire shape:
      - ``message.reasoning_content``: DeepSeek-Reasoner family, some
        OpenAI-compat self-hosts.
      - ``message.thinking``: Qwen3-thinking / DeepSeek-R1 over Ollama,
        some vLLM deployments.
      - ``message.reasoning``: OpenAI o-series via the legacy
        chat-completions shim (newer Responses API uses a different shape
        and goes through a different code path).

    All variants live under ``choices[0].message`` and are billed in
    ``completion_tokens`` even when ``content`` is empty. Returns the
    first non-empty string found, or ``""`` if the model didn't surface
    reasoning. Provider-agnostic — same helper for every OpenAI-shape
    backend so adding a new reasoning model is a price-catalogue edit,
    not a code change.
    """
    for key in ("reasoning_content", "thinking", "reasoning"):
        val = message.get(key)
        if isinstance(val, str) and val:
            return val
    return ""


def _parse_openai_tool_calls(message: dict[str, Any]) -> list[dict[str, Any]]:
    """Translate an OpenAI-compat ``message.tool_calls`` list into the
    harness's canonical ``[{name, input, id}, ...]`` shape.

    OpenAI ships ``arguments`` as a *JSON-encoded string* (not a dict),
    which is one of the most common pitfalls when wiring native tool-use.
    Each call gets a JSON.loads + a fallback that drops malformed calls
    rather than poisoning the patcher with garbage arguments.

    Used by all three OpenAI-shape providers (OpenAI, DeepSeek, Ollama-
    via-OpenAI-compat). Anthropic has its own typed-block parser inline
    in :meth:`AnthropicProvider.chat_completion`.
    """
    raw = message.get("tool_calls") or []
    if not isinstance(raw, list):
        return []
    out: list[dict[str, Any]] = []
    for call in raw:
        if not isinstance(call, dict):
            continue
        fn = call.get("function") or {}
        name = str(fn.get("name") or "").strip()
        if not name:
            continue
        args_raw = fn.get("arguments")
        if isinstance(args_raw, dict):
            args = args_raw
        elif isinstance(args_raw, str):
            try:
                parsed = json.loads(args_raw) if args_raw.strip() else {}
            except json.JSONDecodeError:
                logger.warning(
                    "[gateway] Dropping tool_call '%s' with malformed JSON "
                    "arguments: %r",
                    name, args_raw[:200],
                )
                continue
            if not isinstance(parsed, dict):
                logger.warning(
                    "[gateway] Dropping tool_call '%s' — arguments parsed "
                    "to %s, expected object.",
                    name, type(parsed).__name__,
                )
                continue
            args = parsed
        else:
            args = {}
        out.append({
            "name": name,
            "input": args,
            "id": str(call.get("id") or ""),
        })
    return out


# ---------------------------------------------------------------------------
# 3. DeepSeek Provider Implementation
# ---------------------------------------------------------------------------

class DeepSeekProvider(BaseLLM):
    """DeepSeek API client using OpenAI-compatible /v1/chat/completions endpoint."""

    async def chat_completion(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 4096,
        thinking: bool = False,
        tools: Optional[list[dict[str, Any]]] = None,
        tool_choice: Optional[str] = None,
        **kwargs: Any,
    ) -> LLMResponse:
        client = await self._get_client()
        if tools:
            messages = _normalize_messages_for_openai_tools(messages)
        else:
            # Inherited tool-loop history must not ship raw typed blocks
            # on a tool-less dispatch — DeepSeek 400s the whole request
            # (lumina 019f6e13). See _flatten_tool_turns_for_plain_dispatch.
            messages = _flatten_tool_turns_for_plain_dispatch(messages)
        payload: dict[str, Any] = {
            "model": self.spec.model_id,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if thinking and self.spec.supports_thinking:
            payload["thinking"] = {"type": "enabled"}
        elif self.spec.suppress_reasoning_when_off and not thinking:
            # Reasoning-by-default model on a non-thinking role: tell it NOT to
            # reason so the max_tokens budget produces the patch/tool-call
            # instead of chain-of-thought that truncates at finish_reason=length
            # with empty content (lumina 01a00fdc). Mirrors the {"type":
            # "enabled"} shape the backend already accepts.
            payload["thinking"] = {"type": "disabled"}
        if tools:
            from harness.tool_schemas import (
                resolve_tool_choice_for_thinking,
                to_openai_tool_choice,
                to_openai_tools,
                validate_tool_choice,
            )
            payload["tools"] = to_openai_tools(tools)
            # Only meaningful alongside a non-empty tools array — these
            # backends 400 on a bare tool_choice. validate_tool_choice
            # drops an incoherent value rather than raising, so a bad
            # caller degrades to the provider default instead of killing
            # a paid dispatch.
            _choice = to_openai_tool_choice(
                resolve_tool_choice_for_thinking(
                    validate_tool_choice(tool_choice, tools),
                    thinking=bool(thinking and self.spec.supports_thinking),
                    rejects_forced=self.spec.thinking_rejects_forced_tool_choice,
                )
            )
            if _choice is not None:
                payload["tool_choice"] = _choice

        logger.debug("[deepseek] Sending completion request. model=%s tokens_est=%d", self.spec.model_id, len(messages))

        # Peak/off-peak pricing keys off when the request was SENT, not when
        # it returned: a planning call can run for minutes and must not be
        # repriced because it happened to cross a rate boundary mid-flight.
        _sent_at = _dt.datetime.now(_dt.UTC)
        response = await client.post("/chat/completions", json=payload, timeout=self._post_timeout(kwargs))
        response.raise_for_status()
        data: dict[str, Any] = _parse_json_response(response)
        _check_provider_embedded_error(data)  # audit §4.7

        usage = self.extract_usage(data)
        usage.cost_usd = self.compute_cost(usage, at=_sent_at)

        choice = data.get("choices", [{}])[0]
        message = choice.get("message", {}) or {}
        content = message.get("content") or ""
        reasoning_content = _extract_openai_compat_reasoning(message)
        finish_reason = choice.get("finish_reason", "stop")
        tool_calls = _parse_openai_tool_calls(message)

        return LLMResponse(
            content=content,
            usage=usage,
            model=self.spec.model_id,
            finish_reason=finish_reason,
            raw_response=data,
            tool_calls=tool_calls,
            reasoning_content=reasoning_content,
        )

    def extract_usage(self, raw_response: dict[str, Any]) -> TokenUsage:
        usage_block = raw_response.get("usage", {})
        # DeepSeek reports the cache split two ways. The top-level
        # ``prompt_cache_hit_tokens`` / ``prompt_cache_miss_tokens`` pair is
        # authoritative and sums to ``prompt_tokens``; the OpenAI-compatible
        # ``prompt_tokens_details.cached_tokens`` carries the hit count only.
        # Prefer the explicit pair, fall back to the compat field, and derive
        # the misses by subtraction when only the hit count is available.
        #
        # ``prompt_tokens`` INCLUDES the hits, so handing it to input_tokens
        # unchanged -- as this did until 2026-11-05 -- broke the canonical
        # partition TokenUsage documents and left every downstream cache
        # metric double-counting the hits.
        prompt_details = usage_block.get("prompt_tokens_details") or {}
        _cached = int(
            usage_block.get("prompt_cache_hit_tokens")
            or prompt_details.get("cached_tokens")
            or 0
        )
        _total = int(usage_block.get("prompt_tokens", 0) or 0)
        _miss = usage_block.get("prompt_cache_miss_tokens")
        _uncached = (
            int(_miss) if _miss is not None else max(0, _total - _cached)
        )
        return TokenUsage(
            input_tokens=_uncached,
            output_tokens=usage_block.get("completion_tokens", 0),
            cached_tokens=_cached,
            model_name=self.spec.model_id,
        )

    def compute_cost(
        self, usage: TokenUsage, *, at: Optional[_dt.datetime] = None
    ) -> float:
        # The usage record already carries the canonical partition (see
        # TokenUsage): input_tokens is misses only, so nothing is subtracted
        # here. Subtracting again -- as this method used to -- would have
        # been correct against a raw prompt_tokens and is a double-discount
        # against a normalised one.
        return self.spec.rates_at(at).price(usage)


# ---------------------------------------------------------------------------
# 4. Anthropic Provider Implementation
# ---------------------------------------------------------------------------

class AnthropicProvider(BaseLLM):
    """Anthropic (Claude) API client using /v1/messages endpoint."""

    def _build_headers(self) -> dict[str, str]:
        headers = super()._build_headers()
        # Anthropic uses x-api-key header instead of Authorization Bearer
        headers["x-api-key"] = self.api_key
        # Version is per-model: newer models / features may require a newer
        # date. Pulled from ModelSpec.anthropic_version so .harness_config.json
        # can bump it without code changes.
        headers["anthropic-version"] = self.spec.anthropic_version or "2023-06-01"
        # Remove the Bearer header since Anthropic doesn't use it
        headers.pop("Authorization", None)
        return headers

    async def chat_completion(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 4096,
        thinking: bool = False,
        tools: Optional[list[dict[str, Any]]] = None,
        tool_choice: Optional[str] = None,
        **kwargs: Any,
    ) -> LLMResponse:
        client = await self._get_client()

        # Tool-less dispatch with inherited tool-loop history: Anthropic
        # rejects tool_use/tool_result blocks when no ``tools`` param is
        # declared, same failure class as the OpenAI-shape providers —
        # flatten the typed blocks to text (see
        # _flatten_tool_turns_for_plain_dispatch).
        if not tools:
            messages = _flatten_tool_turns_for_plain_dispatch(messages)

        # Anthropic requires a system prompt separated from the messages array.
        # Extract system message(s) and pass them as the top-level 'system' field.
        system_content: list[str] = []
        anthropic_messages: list[dict[str, Any]] = []
        for msg in messages:
            role = msg.get("role", "user")
            if role == "system":
                content = msg.get("content", "")
                if isinstance(content, str):
                    system_content.append(content)
                elif isinstance(content, list):
                    for block in content:
                        if isinstance(block, dict) and block.get("type") == "text":
                            system_content.append(block.get("text", ""))
                        elif isinstance(block, dict) and block.get("type") not in ("text", None):
                            logger.warning(
                                "[anthropic] Dropping non-text system block of type %r "
                                "— Anthropic's top-level system field supports text only.",
                                block.get("type"),
                            )
            else:
                # Map to Anthropic message format
                anthropic_msg: dict[str, Any] = {"role": role, "content": msg.get("content", "")}
                anthropic_messages.append(anthropic_msg)

        # Anthropic requires messages[0] to be a USER turn. Hoisting the
        # system messages out (above) can expose a leading assistant turn
        # that was only ever interior in the OpenAI-shaped array the graph
        # builds — where an assistant turn after several system messages is
        # perfectly legal.
        #
        # This is not hypothetical. The repair loop builds prompts shaped
        # [system, system, system, system, assistant, system, user, user]
        # for its cross-round context, and 5 of 16 repair dispatches
        # measured on lumina-run5-20260914-2120 would have come out
        # assistant-first here. An operator who routes `repair` at an
        # Anthropic model would see roughly a third of repair rounds
        # rejected — a provider-specific requirement breaking a
        # deliberately model-agnostic path, the same family as the
        # tool_choice and tool-dialect bugs.
        #
        # Fold the leading assistant turn into the system prompt rather
        # than dropping it: it carries the harness's cross-round workspace
        # context, and losing it silently would degrade the repair prompt
        # in a way nothing downstream could detect.
        _folded_lead = 0
        while anthropic_messages and anthropic_messages[0].get("role") != "user":
            lead = anthropic_messages.pop(0)
            lead_text = lead.get("content", "")
            if isinstance(lead_text, str) and lead_text.strip():
                system_content.append(
                    "[Prior assistant turn, moved here because Anthropic "
                    "requires the first message to be a user turn]\n"
                    + lead_text
                )
            _folded_lead += 1
        if _folded_lead:
            logger.debug(
                "[anthropic] Folded %d leading non-user turn(s) into the "
                "system prompt so messages[0] is a user turn.", _folded_lead,
            )

        payload: dict[str, Any] = {
            "model": self.spec.model_id,
            "messages": anthropic_messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }

        # B6 native tool-use. Anthropic accepts the raw
        # ``{name, description, input_schema}`` shape directly via
        # ``tool_schemas.to_anthropic_tools``. When prompt caching is on,
        # the tool array is part of the cacheable prefix — anchor a
        # ``cache_control: ephemeral`` marker on the LAST tool so the
        # whole array caches together.
        if tools:
            from harness.tool_schemas import to_anthropic_tools
            anthropic_tools = to_anthropic_tools(tools)
            if (
                bool(getattr(self, "prompt_cache_enabled", True))
                and bool(self.spec.supports_cache)
                and anthropic_tools
            ):
                # Mutate a copy so the global PATCH_TOOLS list is untouched.
                anthropic_tools[-1] = {
                    **anthropic_tools[-1],
                    "cache_control": {"type": "ephemeral"},
                }
            payload["tools"] = anthropic_tools
            from harness.tool_schemas import (
                resolve_tool_choice_for_thinking,
                to_anthropic_tool_choice,
                validate_tool_choice,
            )
            _choice = to_anthropic_tool_choice(
                resolve_tool_choice_for_thinking(
                    validate_tool_choice(tool_choice, tools),
                    thinking=bool(thinking and self.spec.supports_thinking),
                    rejects_forced=self.spec.thinking_rejects_forced_tool_choice,
                )
            )
            if _choice is not None:
                payload["tool_choice"] = _choice

        # Prompt caching. When the model declares ``supports_cache`` and the
        # gateway has not disabled it via ``prompt_cache_enabled=False``,
        # rewrite the system block into list-of-blocks form with a
        # ``cache_control: ephemeral`` marker. Optionally attach a second
        # breakpoint on the first user message when it carries the
        # immutable preamble (impact analysis / READ_FILE results /
        # planning blueprint). Anthropic allows up to 4 breakpoints;
        # 2 is enough for the harness's stable prefix shape.
        cache_enabled = (
            bool(getattr(self, "prompt_cache_enabled", True))
            and bool(self.spec.supports_cache)
        )
        if system_content:
            joined = "\n\n".join(system_content)
            if cache_enabled:
                payload["system"] = [
                    {
                        "type": "text",
                        "text": joined,
                        "cache_control": {"type": "ephemeral"},
                    }
                ]
            else:
                payload["system"] = joined
        if cache_enabled and anthropic_messages:
            # Mark the first user message as a second cache breakpoint when
            # it's substantial (≥ ~4096 chars ≈ ~1024 tokens — Anthropic's
            # minimum block size for the ephemeral cache). Anything smaller
            # would be ignored by the server, so we keep the legacy string
            # form to avoid noise.
            first = anthropic_messages[0]
            first_content = first.get("content", "")
            if isinstance(first_content, str) and len(first_content) >= 4096:
                first["content"] = [
                    {
                        "type": "text",
                        "text": first_content,
                        "cache_control": {"type": "ephemeral"},
                    }
                ]

        # Extended thinking: must be opted in per request, and Anthropic requires
        # temperature=1.0 with thinking enabled. budget_tokens must be < max_tokens.
        if thinking and self.spec.supports_thinking:
            budget = max(1024, min(self.spec.thinking_budget_tokens, max_tokens - 512))
            payload["thinking"] = {"type": "enabled", "budget_tokens": budget}
            payload["temperature"] = 1.0
            # Ensure max_tokens accommodates the thinking budget + visible reply
            if max_tokens <= budget:
                # Audit §4.16: log when we silently rewrite a caller-supplied
                # max_tokens upward to fit the thinking budget so cost-control
                # surprise doesn't go undetected.
                rewritten = budget + 1024
                logger.warning(
                    "[anthropic] thinking mode: caller-supplied max_tokens=%d "
                    "is below the %d-token thinking budget; rewriting to %d "
                    "(model=%s). Reduce models.%s.thinking_budget_tokens or "
                    "the per-role max_tokens cap to avoid this.",
                    max_tokens, budget, rewritten,
                    self.spec.model_id, self.spec.model_id,
                )
                payload["max_tokens"] = rewritten

        logger.debug("[anthropic] Sending completion request. model=%s thinking=%s",
                     self.spec.model_id, thinking and self.spec.supports_thinking)

        # See DeepSeekProvider: priced at request time, not response time.
        _sent_at = _dt.datetime.now(_dt.UTC)
        response = await client.post("/messages", json=payload, timeout=self._post_timeout(kwargs))
        response.raise_for_status()
        data: dict[str, Any] = _parse_json_response(response)
        _check_provider_embedded_error(data)  # audit §4.7

        usage = self.extract_usage(data)
        usage.cost_usd = self.compute_cost(usage, at=_sent_at)

        # Anthropic returns content as a list of typed blocks. Extract
        # the text parts AND the tool_use blocks separately — the model
        # can emit both in the same turn ("I'll start by reading the
        # file" + a tool_use call). Extended-thinking turns also surface
        # ``type=thinking`` (visible CoT) and ``type=redacted_thinking``
        # (opaque safety-classifier output) blocks; collect them into
        # ``reasoning_content`` so they parallel the OpenAI-shape
        # ``reasoning_content`` field instead of being silently dropped.
        content_blocks = data.get("content", [])
        text_parts: list[str] = []
        reasoning_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        for block in content_blocks:
            btype = block.get("type")
            if btype == "text":
                text_parts.append(block.get("text", ""))
            elif btype == "thinking":
                thought = block.get("thinking") or block.get("text") or ""
                if thought:
                    reasoning_parts.append(thought)
            elif btype == "redacted_thinking":
                # Opaque ciphertext — we can't read it, but mark its
                # presence so debug dumps don't claim no reasoning happened.
                reasoning_parts.append("[redacted_thinking: opaque block from provider]")
            elif btype == "tool_use":
                tool_calls.append({
                    "name": block.get("name", ""),
                    "input": block.get("input") or {},
                    "id": block.get("id", ""),
                })
        content = "\n".join(text_parts)
        reasoning_content = "\n".join(reasoning_parts)

        finish_reason = data.get("stop_reason", "stop")

        return LLMResponse(
            content=content,
            usage=usage,
            model=self.spec.model_id,
            finish_reason=finish_reason,
            raw_response=data,
            tool_calls=tool_calls,
            reasoning_content=reasoning_content,
        )

    def extract_usage(self, raw_response: dict[str, Any]) -> TokenUsage:
        # Anthropic reports cache reads and cache creations separately from
        # input_tokens — they are NOT included in input_tokens. Keep them
        # distinct so compute_cost can price each correctly.
        usage_block = raw_response.get("usage", {})
        return TokenUsage(
            input_tokens=usage_block.get("input_tokens", 0),
            output_tokens=usage_block.get("output_tokens", 0),
            cached_tokens=usage_block.get("cache_read_input_tokens", 0),
            cache_creation_tokens=usage_block.get("cache_creation_input_tokens", 0),
            model_name=self.spec.model_id,
        )

    def compute_cost(
        self, usage: TokenUsage, *, at: Optional[_dt.datetime] = None
    ) -> float:
        # Anthropic billing tiers, all four handled by _Rates.price:
        #   - input_tokens:          full input rate (already net of cache hits,
        #                            which is why this provider needed no
        #                            normalisation in extract_usage)
        #   - cache_read tokens:     cached input rate (~10% of input)
        #   - cache_creation tokens: creation rate (~125% of input), defaulted
        #                            from the input rate when the spec carries
        #                            no explicit figure
        return self.spec.rates_at(at).price(usage)


# ---------------------------------------------------------------------------
# 5. OpenAI Provider Implementation
# ---------------------------------------------------------------------------

class OpenAIProvider(BaseLLM):
    """OpenAI API client using /v1/chat/completions endpoint."""

    async def chat_completion(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 4096,
        thinking: bool = False,
        tools: Optional[list[dict[str, Any]]] = None,
        tool_choice: Optional[str] = None,
        **kwargs: Any,
    ) -> LLMResponse:
        client = await self._get_client()
        if tools:
            messages = _normalize_messages_for_openai_tools(messages)
        else:
            # See _flatten_tool_turns_for_plain_dispatch — raw typed
            # blocks 400 on strict OpenAI-compat deserializers.
            messages = _flatten_tool_turns_for_plain_dispatch(messages)
        # Strict backends (Moonshot) 400 on empty-content turns that
        # DeepSeek/OpenAI tolerate; substitute a placeholder so a stray
        # empty message can't abort the run. See _ensure_nonempty_message_content.
        messages = _ensure_nonempty_message_content(messages)
        # Some models (e.g. Moonshot Kimi K3 / kimi-latest) 400 on any
        # temperature but one fixed value; honor the spec override when set.
        if self.spec.fixed_temperature is not None and temperature != self.spec.fixed_temperature:
            logger.debug(
                "[openai] Overriding temperature %s -> %s for model=%s (fixed_temperature)",
                temperature, self.spec.fixed_temperature, self.spec.model_id,
            )
            temperature = self.spec.fixed_temperature
        payload: dict[str, Any] = {
            "model": self.spec.model_id,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if tools:
            from harness.tool_schemas import (
                resolve_tool_choice_for_thinking,
                to_openai_tool_choice,
                to_openai_tools,
                validate_tool_choice,
            )
            payload["tools"] = to_openai_tools(tools)
            # Only meaningful alongside a non-empty tools array — these
            # backends 400 on a bare tool_choice. validate_tool_choice
            # drops an incoherent value rather than raising, so a bad
            # caller degrades to the provider default instead of killing
            # a paid dispatch.
            _choice = to_openai_tool_choice(
                resolve_tool_choice_for_thinking(
                    validate_tool_choice(tool_choice, tools),
                    thinking=bool(thinking and self.spec.supports_thinking),
                    rejects_forced=self.spec.thinking_rejects_forced_tool_choice,
                )
            )
            if _choice is not None:
                payload["tool_choice"] = _choice

        logger.debug("[openai] Sending completion request. model=%s", self.spec.model_id)

        # Peak/off-peak pricing keys off when the request was SENT, not when
        # it returned: a planning call can run for minutes and must not be
        # repriced because it happened to cross a rate boundary mid-flight.
        _sent_at = _dt.datetime.now(_dt.UTC)
        response = await client.post("/chat/completions", json=payload, timeout=self._post_timeout(kwargs))
        response.raise_for_status()
        data: dict[str, Any] = _parse_json_response(response)
        _check_provider_embedded_error(data)  # audit §4.7

        usage = self.extract_usage(data)
        usage.cost_usd = self.compute_cost(usage, at=_sent_at)

        choice = data.get("choices", [{}])[0]
        message = choice.get("message", {}) or {}
        content = message.get("content") or ""
        reasoning_content = _extract_openai_compat_reasoning(message)
        finish_reason = choice.get("finish_reason", "stop")
        tool_calls = _parse_openai_tool_calls(message)

        return LLMResponse(
            content=content,
            usage=usage,
            model=self.spec.model_id,
            finish_reason=finish_reason,
            raw_response=data,
            tool_calls=tool_calls,
            reasoning_content=reasoning_content,
        )

    def extract_usage(self, raw_response: dict[str, Any]) -> TokenUsage:
        usage_block = raw_response.get("usage", {})
        # OpenAI's prompt_tokens INCLUDES prompt_tokens_details.cached_tokens,
        # so the hits come out here to keep TokenUsage's partition canonical.
        prompt_details = usage_block.get("prompt_tokens_details") or {}
        _cached = int(prompt_details.get("cached_tokens") or 0)
        return TokenUsage(
            input_tokens=max(0, int(usage_block.get("prompt_tokens", 0) or 0) - _cached),
            output_tokens=usage_block.get("completion_tokens", 0),
            cached_tokens=_cached,
            model_name=self.spec.model_id,
        )

    def compute_cost(
        self, usage: TokenUsage, *, at: Optional[_dt.datetime] = None
    ) -> float:
        # OpenAI reports prompt_tokens INCLUSIVE of its cached slice, so
        # extract_usage already removed it; the full-rate and cached-rate
        # terms here are disjoint by construction.
        return self.spec.rates_at(at).price(usage)


# ---------------------------------------------------------------------------
# 6. Ollama (Local) Provider Implementation
# ---------------------------------------------------------------------------

class GoogleProvider(OpenAIProvider):
    """Google Gemini via its OpenAI-compatible endpoint.

    Piggybacks on OpenAIProvider — Gemini exposes chat.completions at
    ``https://generativelanguage.googleapis.com/v1beta/openai/`` with the
    same Bearer-auth wire shape. The only real delta is the API-key env
    var: Google's own docs use ``GEMINI_API_KEY``; ``GOOGLE_API_KEY`` is
    also common in gcloud contexts. We honor both.
    """

    def __init__(
        self,
        spec: ModelSpec,
        api_key: Optional[str] = None,
        ssl_verify: Union[bool, str] = True,
    ):
        # Resolution: explicit arg → GEMINI_API_KEY → GOOGLE_API_KEY → config.
        # BaseLLM would only try GOOGLE_API_KEY (spec.provider.upper() + _API_KEY),
        # so pre-resolve here.
        resolved = (
            api_key
            or os.environ.get("GEMINI_API_KEY", "")
            or os.environ.get("GOOGLE_API_KEY", "")
            or spec.api_key
        )
        super().__init__(spec, api_key=resolved, ssl_verify=ssl_verify)


class MoonshotProvider(OpenAIProvider):
    """Moonshot AI (Kimi) via its OpenAI-compatible endpoint.

    Piggybacks on :class:`OpenAIProvider` — Moonshot exposes
    ``/v1/chat/completions`` with the same Bearer-auth wire shape, the
    same ``usage`` block (``prompt_tokens`` / ``completion_tokens`` /
    ``prompt_tokens_details.cached_tokens``), OpenAI-shape ``tools`` /
    ``tool_calls`` for native function calling, and a ``reasoning``
    field on thinking variants that ``_extract_openai_compat_reasoning``
    already reads. So chat_completion / extract_usage / compute_cost all
    inherit unchanged; the only Moonshot-specific piece is the default
    endpoint.

    Key resolution is BaseLLM's default ``MOONSHOT_API_KEY`` rule
    (``spec.provider.upper()`` + ``_API_KEY``) — no alias, so the config
    validator's :func:`~harness.cli.find_missing_api_keys` (which gates
    on that same computed name) and this client always agree on which
    env var is required.

    Region: the default host is the international endpoint
    ``https://api.moonshot.ai/v1``. Point ``api_base_url`` at
    ``https://api.moonshot.cn/v1`` in the model's config entry for the
    mainland-China platform. The default here is a fallback for a config
    entry that omits ``api_base_url``; a bare
    :class:`OpenAIProvider` mapping would 400 with an empty base URL.
    """

    _DEFAULT_BASE_URL = "https://api.moonshot.ai/v1"

    def __init__(
        self,
        spec: ModelSpec,
        api_key: Optional[str] = None,
        ssl_verify: Union[bool, str] = True,
    ):
        if not (spec.api_base_url or "").strip():
            spec = replace(spec, api_base_url=self._DEFAULT_BASE_URL)
        super().__init__(spec, api_key=api_key, ssl_verify=ssl_verify)


class OllamaProvider(BaseLLM):
    """Ollama local inference server using OpenAI-compatible /v1/chat/completions endpoint."""

    def _build_headers(self) -> dict[str, str]:
        # Ollama doesn't require an API key; skip Authorization header
        return {"Content-Type": "application/json"}

    async def chat_completion(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 4096,
        thinking: bool = False,
        tools: Optional[list[dict[str, Any]]] = None,
        tool_choice: Optional[str] = None,
        **kwargs: Any,
    ) -> LLMResponse:
        client = await self._get_client()
        if tools:
            messages = _normalize_messages_for_openai_tools(messages)
        else:
            # See _flatten_tool_turns_for_plain_dispatch — raw typed
            # blocks 400 on strict OpenAI-compat deserializers.
            messages = _flatten_tool_turns_for_plain_dispatch(messages)
        payload: dict[str, Any] = {
            "model": self.spec.model_id,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if tools:
            from harness.tool_schemas import (
                resolve_tool_choice_for_thinking,
                to_openai_tool_choice,
                to_openai_tools,
                validate_tool_choice,
            )
            payload["tools"] = to_openai_tools(tools)
            # Only meaningful alongside a non-empty tools array — these
            # backends 400 on a bare tool_choice. validate_tool_choice
            # drops an incoherent value rather than raising, so a bad
            # caller degrades to the provider default instead of killing
            # a paid dispatch.
            _choice = to_openai_tool_choice(
                resolve_tool_choice_for_thinking(
                    validate_tool_choice(tool_choice, tools),
                    thinking=bool(thinking and self.spec.supports_thinking),
                    rejects_forced=self.spec.thinking_rejects_forced_tool_choice,
                )
            )
            if _choice is not None:
                payload["tool_choice"] = _choice

        logger.debug("[ollama] Sending completion request. model=%s", self.spec.model_id)

        # No send-time stamp here: local inference is free, so there is no
        # rate to resolve against the clock.
        response = await client.post("/chat/completions", json=payload, timeout=self._post_timeout(kwargs))
        response.raise_for_status()
        data: dict[str, Any] = _parse_json_response(response)
        _check_provider_embedded_error(data)  # audit §4.7

        usage = self.extract_usage(data)
        usage.cost_usd = 0.0  # Local inference is free

        choice = data.get("choices", [{}])[0]
        message = choice.get("message", {}) or {}
        content = message.get("content") or ""
        reasoning_content = _extract_openai_compat_reasoning(message)
        finish_reason = choice.get("finish_reason", "stop")
        tool_calls = _parse_openai_tool_calls(message)

        return LLMResponse(
            content=content,
            usage=usage,
            model=self.spec.model_id,
            finish_reason=finish_reason,
            raw_response=data,
            tool_calls=tool_calls,
            reasoning_content=reasoning_content,
        )

    def extract_usage(self, raw_response: dict[str, Any]) -> TokenUsage:
        usage_block = raw_response.get("usage", {})
        return TokenUsage(
            input_tokens=usage_block.get("prompt_tokens", 0),
            output_tokens=usage_block.get("completion_tokens", 0),
            cached_tokens=0,
            model_name=self.spec.model_id,
        )

    def compute_cost(
        self, usage: TokenUsage, *, at: Optional[_dt.datetime] = None
    ) -> float:
        return 0.0  # Local models incur no API cost


# ---------------------------------------------------------------------------
# 7. Provider Factory
# ---------------------------------------------------------------------------

_provider_classes: dict[str, type[BaseLLM]] = {
    "deepseek": DeepSeekProvider,
    "anthropic": AnthropicProvider,
    "openai": OpenAIProvider,
    "google": GoogleProvider,
    "moonshot": MoonshotProvider,
    "ollama": OllamaProvider,
}


def create_provider(
    model_key: str,
    api_key: Optional[str] = None,
    ssl_verify: Union[bool, str] = True,
) -> BaseLLM:
    """
    Factory: create the correct BaseLLM provider for a given model key.

    Args:
        model_key: Canonical model key (e.g., 'openai:gpt-4o').
        api_key: Optional API key override. Falls back to environment variable.
        ssl_verify: TLS verification setting passed to httpx. Pass a CA bundle
                    path (str) for corporate proxies, or False for air-gapped
                    environments (not recommended for production).

    Returns:
        A configured BaseLLM provider instance.

    Raises:
        ValueError: If the model is not registered or the provider is unrecognized.
    """
    spec = get_model_spec(model_key)
    if spec is None:
        raise HarnessConfigError(
            f"Model '{model_key}' is not registered. "
            f"Register it via config/config.json 'models' section or gateway.register_model()."
        )
    provider_name = spec.provider
    cls = _provider_classes.get(provider_name)
    if cls is None:
        raise HarnessConfigError(
            f"Unknown provider '{provider_name}' for model '{model_key}'. "
            f"Supported providers: {list(_provider_classes.keys())}"
        )
    return cls(spec, api_key=api_key or spec.api_key, ssl_verify=ssl_verify)


# ---------------------------------------------------------------------------
# 8. Token Counting Utility (Pre-flight Context Window Guard)
# ---------------------------------------------------------------------------

# Optional real-tokenizer cache. tiktoken is NOT a hard dependency — when it
# is installed the harness uses it for accurate token counts (OpenAI / DeepSeek
# are exact; other providers are a close BPE proxy), and otherwise falls back
# to the chars/4 heuristic below. `pip install tiktoken` to enable accuracy;
# nothing breaks without it. Resolved once and cached (encoder init is slow).
_TIKTOKEN_ENCODER: Any = None
_TIKTOKEN_RESOLVED: bool = False


def _tiktoken_encoder() -> Any:
    """Return a cached tiktoken encoder, or None when tiktoken isn't
    installed. Never raises."""
    global _TIKTOKEN_ENCODER, _TIKTOKEN_RESOLVED
    if _TIKTOKEN_RESOLVED:
        return _TIKTOKEN_ENCODER
    _TIKTOKEN_RESOLVED = True
    try:
        import tiktoken
        try:
            _TIKTOKEN_ENCODER = tiktoken.get_encoding("o200k_base")
        except Exception:  # noqa: BLE001 — older tiktoken lacks o200k
            _TIKTOKEN_ENCODER = tiktoken.get_encoding("cl100k_base")
    except Exception:  # noqa: BLE001 — tiktoken not installed / import failure
        _TIKTOKEN_ENCODER = None
    return _TIKTOKEN_ENCODER


def count_text_tokens(text: str) -> int:
    """Best-effort token count for a single string.

    Uses a real BPE tokenizer (tiktoken) when available — accurate for
    OpenAI / DeepSeek, a close proxy for other providers — and falls back to
    the ~4-chars-per-token heuristic otherwise. Never raises; the fallback is
    byte-identical to the harness's historical estimate so budget/context
    behaviour is unchanged when tiktoken isn't installed.
    """
    if not text:
        return 0
    enc = _tiktoken_encoder()
    if enc is not None:
        try:
            return len(enc.encode(text, disallowed_special=()))
        except Exception:  # noqa: BLE001 — fall through to heuristic
            pass
    return max(1, len(text) // 4)


def estimate_token_count(messages: list[dict[str, Any]]) -> int:
    """
    Token estimation for pre-flight context-window checks.

    Uses :func:`count_text_tokens` (real tokenizer when tiktoken is installed,
    chars/4 heuristic otherwise) per message, plus a small per-message
    overhead for role markers / formatting. Sufficient for the 85% guardrail.
    """
    total_tokens = 0
    for msg in messages:
        content = msg.get("content", "")
        if isinstance(content, str):
            total_tokens += count_text_tokens(content)
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, dict):
                    total_tokens += count_text_tokens(str(block))
        total_tokens += 12  # ~role markers + formatting overhead per message
    return max(1, total_tokens)


# ---------------------------------------------------------------------------
# 9. Prefix Caching Anchor Utility
# ---------------------------------------------------------------------------

def ensure_prefix_cache_anchor(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Guarantee that the immutable system prompt is anchored at messages[0].

    This is critical for provider prompt caching (DeepSeek and Anthropic both
    offer discounted rates for repeated prefix content). The system prompt
    must never be moved, modified, or truncated — it stays at position 0 always.

    If the first message is not a system message, this utility logs a warning
    but does not reorder (to avoid destroying conversation semantics).
    """
    if not messages:
        return messages

    first = messages[0]
    if first.get("role") != "system":
        logger.warning(
            "[gateway] messages[0] is not a system message (role='%s'). "
            "Prefix caching discounts may not apply.",
            first.get("role"),
        )

    # Compute a content hash of the system prompt for cache-hit tracking
    if first.get("role") == "system":
        content = first.get("content", "")
        content_hash = hashlib.sha256(
            content.encode("utf-8") if isinstance(content, str) else json.dumps(content, sort_keys=True).encode("utf-8")
        ).hexdigest()[:16]
        logger.debug("[gateway] System prompt anchor hash: %s", content_hash)

    return messages


def hash_stable_prefix(
    messages: list[dict[str, Any]],
    n_stable: int = 2,
    *,
    tools: Optional[list[dict[str, Any]]] = None,
) -> str:
    """Hash the first ``n_stable`` messages of a request payload.

    Used by :class:`Gateway` to detect prefix drift across calls in the
    same (session, role) pair. OpenAI and DeepSeek auto-caches only fire
    when the request prefix is byte-identical; even one whitespace drift
    kills the hit. When this hash changes between consecutive calls for
    the same role, the gateway logs a warning + emits the
    ``cache_prefix_drift`` observability event so we can trace the leak
    back to the graph node that mutated a "should be stable" segment.

    ``tools`` is folded into the hash when native tool-use is on —
    Anthropic includes the tool array in its cacheable prefix, so a
    change to the tool definitions has the same cache-miss footprint as
    a change to the system prompt. We surface it through the same
    drift-detection channel.

    The hash is deterministic across processes (no Python ``hash()`` salt),
    so it's safe to compare across resumed sessions. SHA-256 is overkill
    for collision resistance here but matches what
    ``ensure_prefix_cache_anchor`` already uses and stays under 5 µs per
    call.
    """
    h = hashlib.sha256()
    for msg in messages[: max(0, n_stable)]:
        role = msg.get("role", "")
        content = msg.get("content", "")
        h.update(role.encode("utf-8") if isinstance(role, str) else str(role).encode("utf-8"))
        h.update(b"|")
        if isinstance(content, str):
            h.update(content.encode("utf-8"))
        else:
            h.update(json.dumps(content, sort_keys=True, default=str).encode("utf-8"))
        h.update(b"\n---\n")
    if tools:
        h.update(b"tools:")
        h.update(json.dumps(tools, sort_keys=True, default=str).encode("utf-8"))
    return h.hexdigest()


def _serialize_prefix_for_diff(
    messages: list[dict[str, Any]],
    n_stable: int = 2,
) -> str:
    """Phase 3(b) — return a stable text serialisation of the first
    ``n_stable`` messages so a subsequent call can diff against it.

    Uses the same shape rules as ``hash_stable_prefix`` (role|content
    blocks separated by ``\\n---\\n``) so the diff aligns with the hash
    boundaries the cache-drift detector saw. JSON content is serialised
    with sort_keys=True to ensure dict ordering doesn't cause spurious
    diffs.
    """
    parts: list[str] = []
    for msg in messages[: max(0, n_stable)]:
        role = msg.get("role", "")
        content = msg.get("content", "")
        if isinstance(content, str):
            content_str = content
        else:
            content_str = json.dumps(content, sort_keys=True, default=str)
        parts.append(f"{role}|{content_str}")
    return "\n---\n".join(parts)


def _summarize_prefix_diff(
    *, old: str, new: str, max_excerpt_chars: int = 240,
) -> dict[str, Any]:
    """Phase 3(b) — produce a compact, observability-event-friendly
    summary of where two prefix snapshots first diverge.

    Returns a dict with:
      ``size_old`` / ``size_new`` — byte length of each snapshot
      ``first_diff_offset`` — character offset where they first differ
      ``first_diff_line`` — 1-indexed line where they first differ
      ``before_excerpt`` — short slice from the OLD prefix at the
        divergence point (so the post-mortem can see what was there)
      ``after_excerpt`` — short slice from the NEW prefix at the
        divergence point (so the post-mortem can see what changed it)

    When the snapshots are byte-identical (drift hash false-positive,
    rare but possible with collision-resistant SHA-256 we can rule it
    out), returns ``{"identical": True}``.
    """
    if old == new:
        return {"identical": True}
    n = min(len(old), len(new))
    first_diff = n  # default if one is a strict prefix of the other
    for i in range(n):
        if old[i] != new[i]:
            first_diff = i
            break
    line_no = old.count("\n", 0, first_diff) + 1
    half = max_excerpt_chars // 2
    before = old[max(0, first_diff - half): first_diff + half]
    after = new[max(0, first_diff - half): first_diff + half]
    return {
        "size_old": len(old),
        "size_new": len(new),
        "first_diff_offset": first_diff,
        "first_diff_line": line_no,
        "before_excerpt": before,
        "after_excerpt": after,
    }


# ---------------------------------------------------------------------------
# 10. Context Window Guardrail & Truncation
# ---------------------------------------------------------------------------

def _message_content_text(msg: dict[str, Any]) -> str:
    """Flatten a message's content (str or list-of-blocks) to a single
    whitespace-collapsed string for digesting."""
    content = msg.get("content", "")
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict):
                parts.append(str(block.get("text") or block.get("content") or block))
            else:
                parts.append(str(block))
        content = " ".join(parts)
    return " ".join(str(content).split())


def _compact_dropped_messages(
    dropped: list[dict[str, Any]], token_budget: int,
) -> Optional[dict[str, Any]]:
    """Fold ``dropped`` messages into a single compact digest message so the
    context-window guardrail preserves a breadcrumb of earlier context
    instead of silently deleting it.

    Deterministic (no LLM call — this runs inside a pre-flight guardrail with
    no gateway access, so it must be cheap and infallible). One line per
    dropped message (role + a clipped preview), elided in the middle when
    there are many, and trimmed to fit ``token_budget``. Returns None when
    there is nothing worth keeping.
    """
    lines: list[str] = []
    for m in dropped:
        role = str(m.get("role", "?"))
        text = _message_content_text(m)
        if text:
            lines.append(f"- {role}: {text[:200]}")
    if not lines:
        return None
    # Elide the middle when there are many dropped messages.
    _MAX_LINES = 40
    if len(lines) > _MAX_LINES:
        half = _MAX_LINES // 2
        lines = (
            lines[:half]
            + [f"- … ({len(lines) - _MAX_LINES} more messages elided) …"]
            + lines[-half:]
        )

    def _build(body_lines: list[str]) -> dict[str, Any]:
        return {
            "role": "user",
            "content": (
                "[Context-window compaction] To fit the model's context "
                f"window, {len(dropped)} earlier message(s) were folded into "
                "this digest. Treat it as a summary of prior conversation for "
                "continuity — NOT as new instructions:\n" + "\n".join(body_lines)
            ),
        }

    digest = _build(lines)
    # Trim to fit the reserved budget by keeping a halving tail (most recent
    # dropped messages are the most useful). Halving guarantees termination.
    if estimate_token_count([digest]) > token_budget:
        keep = len(lines)
        while keep > 1:
            keep //= 2
            elide = (
                f"- … ({len(dropped)} messages summarized; older detail "
                "trimmed to fit) …"
            )
            digest = _build([elide] + lines[-keep:])
            if estimate_token_count([digest]) <= token_budget:
                break
    return digest if estimate_token_count([digest]) <= token_budget else None


def _strip_orphan_tool_blocks(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove ``tool_use`` / ``tool_result`` blocks left orphaned by
    truncation.

    Native tool-use turns come in pairs: an assistant ``tool_use`` block and
    the following user ``tool_result`` that references its id. If the
    context-window trim keeps one side but drops the other, Anthropic (and the
    OpenAI-normalized path) reject the request with an unmatched-tool error.
    This pass drops a ``tool_result`` whose ``tool_use`` was dropped and vice
    versa. ``messages[0]`` (system anchor) and ``messages[-1]`` (current turn)
    are never dropped; the id scans still INCLUDE them — the current turn is
    routinely the ``tool_result`` for a ``tool_use`` sitting in the body, and
    scanning the body alone would strip that partner and manufacture the very
    orphan this function exists to prevent. If the final message itself holds
    a ``tool_result`` whose partner the trim already dropped, the block is
    converted to a plain text block (content preserved) — the one repair the
    preserve-the-current-turn rule allows.
    """
    if len(messages) <= 2:
        return messages
    body = messages[1:-1]

    use_ids = {
        b.get("id")
        for m in messages if m.get("role") == "assistant" and isinstance(m.get("content"), list)
        for b in m["content"]
        if isinstance(b, dict) and b.get("type") == "tool_use"
    }
    # Drop tool_result blocks whose tool_use is gone (and messages emptied by it).
    stage1: list[dict[str, Any]] = []
    for m in body:
        c = m.get("content")
        if m.get("role") == "user" and isinstance(c, list):
            nb = [b for b in c if not (isinstance(b, dict)
                  and b.get("type") == "tool_result" and b.get("tool_use_id") not in use_ids)]
            if not nb:
                continue
            if len(nb) != len(c):
                m = {**m, "content": nb}
        stage1.append(m)

    result_ids = {
        b.get("tool_use_id")
        for m in (stage1 + [messages[-1]])
        if m.get("role") == "user" and isinstance(m.get("content"), list)
        for b in m["content"]
        if isinstance(b, dict) and b.get("type") == "tool_result"
    }
    # Drop tool_use blocks whose tool_result is gone (and messages emptied by it).
    stage2: list[dict[str, Any]] = []
    for m in stage1:
        c = m.get("content")
        if m.get("role") == "assistant" and isinstance(c, list):
            nb = [b for b in c if not (isinstance(b, dict)
                  and b.get("type") == "tool_use" and b.get("id") not in result_ids)]
            if not nb:
                continue
            if len(nb) != len(c):
                m = {**m, "content": nb}
        stage2.append(m)

    # Final message: a tool_result whose tool_use the trim dropped can't be
    # deleted (it's the current turn) — convert it to a text block so the
    # provider doesn't reject the request outright.
    final = messages[-1]
    kept_use_ids = {
        b.get("id")
        for m in ([messages[0]] + stage2)
        if m.get("role") == "assistant" and isinstance(m.get("content"), list)
        for b in m["content"]
        if isinstance(b, dict) and b.get("type") == "tool_use"
    }
    fc = final.get("content")
    if final.get("role") == "user" and isinstance(fc, list):
        kept: list[Any] = []
        converted: list[dict[str, Any]] = []
        for b in fc:
            if (isinstance(b, dict) and b.get("type") == "tool_result"
                    and b.get("tool_use_id") not in kept_use_ids):
                inner = b.get("content")
                if isinstance(inner, list):
                    inner = "\n".join(
                        str(x.get("text", "")) for x in inner
                        if isinstance(x, dict)
                    )
                converted.append({
                    "type": "text",
                    "text": (
                        "[tool result — its originating tool call was "
                        "trimmed for context]\n" + str(inner or "")
                    ),
                })
            else:
                kept.append(b)
        if converted:
            # Converted blocks go AFTER every surviving block, never in
            # the orphan's original slot: Anthropic requires the
            # tool_result blocks of a user message to come first, so an
            # in-place conversion sitting before a surviving tool_result
            # ([text, tool_result]) recreates the guaranteed-rejection
            # class this whole function exists to prevent.
            final = {**final, "content": kept + converted}

    return [messages[0]] + stage2 + [final]


async def check_context_window(
    messages: list[dict[str, Any]],
    spec: ModelSpec,
    threshold_pct: float = 0.85,
) -> list[dict[str, Any]]:
    """
    Pre-flight context window guardrail.

    If the estimated token count exceeds `threshold_pct` of the model's
    context window, aggressively truncate older non-system messages until
    the payload fits within the threshold.

    Truncation strategy:
        1. Always keep messages[0] (the system prompt anchor).
        2. Always keep the last user message (the current request).
        3. Drop the oldest non-system, non-current messages first.
        4. If still over threshold after dropping all trimmable messages, raise.

    Args:
        messages: The full conversation messages array.
        spec: The target model's specification (context_window limit).
        threshold_pct: Fraction of context window at which to start truncating.

    Returns:
        A (possibly truncated) messages list.

    Raises:
        ValueError: If the payload cannot be reduced below the threshold.
    """
    max_tokens = spec.context_window
    threshold = int(max_tokens * threshold_pct)
    estimated = estimate_token_count(messages)

    if estimated <= threshold:
        logger.debug("[gateway] Token estimate %d within threshold %d/%d.", estimated, threshold, max_tokens)
        return messages

    logger.warning(
        "[gateway] Token estimate %d exceeds %d%% threshold (%d/%d). Truncating conversation.",
        estimated,
        int(threshold_pct * 100),
        threshold,
        max_tokens,
    )

    if len(messages) <= 2:
        # Only system prompt + current user message; can't truncate further
        raise ValueError(
            f"Cannot reduce payload below {estimate_token_count(messages)} tokens. "
            f"Model context window: {max_tokens}. Consider splitting the task."
        )

    # Core strategy: keep system prompt [0] and last message [-1]
    preserved = [messages[0], messages[-1]]
    preserved_count = estimate_token_count(preserved)

    # If even just the system prompt + last message exceeds threshold, fail
    if preserved_count > threshold:
        raise ValueError(
            f"System prompt + current message alone exceed the context threshold "
            f"({preserved_count} > {threshold}). Reduce the system prompt size or split the task."
        )

    # Reserve a small slice of the budget for a compaction digest so the
    # messages we drop leave a breadcrumb instead of a silent gap. Capped so
    # the digest can never crowd out real recent context.
    digest_reserve = min(1000, max(256, threshold // 8))

    # Build truncated list: system + most recent N messages that fit, keeping
    # room for the digest.
    truncated = [messages[0]]
    available_budget = (
        threshold
        - estimate_token_count(truncated)
        - estimate_token_count([messages[-1]])
        - digest_reserve
    )

    # Fill from the end (most recent first) excluding system[0] and last[-1].
    middle_messages = messages[1:-1]
    insertion_point = 1  # After system prompt
    kept_ids: set[int] = set()

    for msg in reversed(middle_messages):
        msg_estimate = estimate_token_count([msg])
        if msg_estimate <= available_budget:
            truncated.insert(insertion_point, msg)
            available_budget -= msg_estimate
            kept_ids.add(id(msg))
        # Don't break — a subsequent (older, smaller) message may still fit.

    # Everything we couldn't keep gets folded into one digest message,
    # inserted right after the system prompt (oldest-context position).
    dropped = [m for m in middle_messages if id(m) not in kept_ids]
    digest = _compact_dropped_messages(dropped, digest_reserve) if dropped else None
    if digest is not None:
        truncated.insert(1, digest)

    truncated.append(messages[-1])

    # Drop any tool_use/tool_result blocks orphaned by the trim so the
    # provider doesn't reject an unmatched pair (native tool-use turns).
    truncated = _strip_orphan_tool_blocks(truncated)

    final_estimate = estimate_token_count(truncated)
    logger.info(
        "[gateway] Compaction complete. %d → %d messages (%d folded into a "
        "digest), %d → ~%d tokens.",
        len(messages),
        len(truncated),
        len(dropped),
        estimated,
        final_estimate,
    )
    return truncated


# ---------------------------------------------------------------------------
# 11. Exponential Backoff with Jitter
# ---------------------------------------------------------------------------

async def retry_with_backoff(
    fn: Callable[..., Awaitable[LLMResponse]],
    *args: Any,
    max_retries: int = 5,
    base_delay: float = 1.0,
    max_delay: float = 60.0,
    max_total_seconds: float = 300.0,
    rate_limit_observer: Optional[Callable[[], None]] = None,
    **kwargs: Any,
) -> LLMResponse:
    """
    Execute an async LLM call with exponential backoff + random jitter.

    Handles HTTP 429 (rate limit), 5xx (server errors), connection errors,
    AND read/connect/write timeouts (audit §4.1 — these all derive from
    ``httpx.TimeoutException`` which the earlier except clause omitted).

    After max_retries OR after ``max_total_seconds`` of cumulative sleep
    (audit §4.13), re-raises the last exception. Headers like
    ``Retry-After: 86400`` are now clamped to ``max_delay`` so a
    misconfigured provider can't make a single dispatch sleep for 24h.

    Jitter applied to the clamped delay (audit §4.12) so that long
    backoffs don't collapse to ~max_delay-floor with zero variance —
    that produced synchronized retry storms across concurrent dispatches.

    ``rate_limit_observer`` (audit §4.2): invoked once per 429 received,
    not just once per fully-exhausted dispatch — the gateway uses this
    to drive the circuit breaker on individual 429s.

    Backoff: ``delay = min(base_delay * 2^attempt, max_delay)``
             then jittered via ``delay * (0.5 + random * 0.5)``.
    """
    last_exception: Optional[Exception] = None
    cumulative_sleep = 0.0
    for attempt in range(max_retries + 1):
        try:
            return await fn(*args, **kwargs)
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            if status == 429:
                if rate_limit_observer is not None:
                    try:
                        rate_limit_observer()
                    except Exception:  # noqa: BLE001
                        pass
                delay = _delay_from_rate_limit_headers(exc.response.headers, base_delay, attempt)
                logger.warning("[gateway] Rate limited (429). Attempt %d/%d. Delay=%.2fs",
                                attempt + 1, max_retries + 1, delay)
            elif status >= 500:
                delay = base_delay * (2 ** attempt)
                logger.warning("[gateway] Server error (%d). Attempt %d/%d.", status, attempt + 1, max_retries + 1)
            else:
                raise  # Non-retryable HTTP error (4xx except 429)
            last_exception = exc
        except httpx.TimeoutException as exc:
            # Audit §4.1: Connect / Read / Write / Pool timeouts all
            # derive from TimeoutException — catching them here makes
            # the most common transient failure mode retryable.
            delay = base_delay * (2 ** attempt)
            logger.warning("[gateway] Timeout (%s). Attempt %d/%d. %s",
                           type(exc).__name__, attempt + 1, max_retries + 1, exc)
            last_exception = exc
        except (httpx.ConnectError, httpx.ReadError, httpx.RemoteProtocolError) as exc:
            delay = base_delay * (2 ** attempt)
            logger.warning("[gateway] Connection error. Attempt %d/%d. %s", attempt + 1, max_retries + 1, exc)
            last_exception = exc

        if attempt < max_retries:
            # Clamp to max_delay BEFORE applying jitter so jitter range
            # stays meaningful at high attempts (audit §4.12).
            delay = min(delay, max_delay)
            jittered = delay * (0.5 + random.random() * 0.5)
            # Enforce overall budget on cumulative sleep (audit §4.13).
            if cumulative_sleep + jittered > max_total_seconds:
                logger.warning(
                    "[gateway] Backoff cumulative-sleep budget (%.0fs) "
                    "exhausted after %d attempt(s); giving up.",
                    max_total_seconds, attempt + 1,
                )
                break
            cumulative_sleep += jittered
            logger.debug("[gateway] Backing off for %.2fs before retry.", jittered)
            await asyncio.sleep(jittered)

    raise last_exception  # type: ignore[misc]


def _delay_from_rate_limit_headers(
    headers: Any, base_delay: float, attempt: int
) -> float:
    """
    Compute the retry delay from common rate-limit response headers.

    Recognized (in priority order):
      - ``Retry-After``: seconds (numeric) or HTTP-date (RFC 7231)
      - ``anthropic-ratelimit-tokens-reset`` / ``-requests-reset``: ISO 8601 datetime
      - ``X-RateLimit-Reset``: epoch seconds (OpenAI-style)
      - ``RateLimit-Reset``: seconds-from-now (RFC 9651)

    Falls back to exponential backoff if no header is parseable.
    """
    from datetime import datetime, timezone

    # 1. Retry-After (numeric seconds or HTTP-date). Clamp to a sane
    # ceiling so a misconfigured provider returning ``Retry-After: 86400``
    # can't make us sleep for 24h on a single dispatch (audit §4.13).
    _RA_MAX = 300.0
    retry_after = headers.get("Retry-After")
    if retry_after is not None:
        try:
            return max(0.0, min(float(retry_after), _RA_MAX))
        except ValueError:
            try:
                from email.utils import parsedate_to_datetime
                dt = parsedate_to_datetime(retry_after)
                delta = (dt - datetime.now(timezone.utc)).total_seconds()
                if delta > 0:
                    return min(delta, _RA_MAX)
            except (TypeError, ValueError):
                pass

    # 2. Anthropic-specific reset timestamps (ISO 8601 UTC)
    for key in ("anthropic-ratelimit-tokens-reset", "anthropic-ratelimit-requests-reset"):
        reset = headers.get(key)
        if reset:
            try:
                dt = datetime.fromisoformat(reset.replace("Z", "+00:00"))
                delta = (dt - datetime.now(timezone.utc)).total_seconds()
                if delta > 0:
                    # Audit §4.15: cap so a malformed future timestamp
                    # can't pin one dispatch for hours.
                    return min(delta, _RA_MAX)
            except (TypeError, ValueError):
                pass

    # 3. OpenAI X-RateLimit-Reset (epoch seconds). Audit §4.15: the
    # earlier ``target > now`` heuristic misclassified stale epoch
    # values that happen to be in the past, returning the raw value
    # (1.7 billion seconds) as the delay. Cap both interpretations to
    # ``_RA_MAX`` so a malformed header can never make us sleep
    # forever.
    x_reset = headers.get("X-RateLimit-Reset") or headers.get("x-ratelimit-reset-requests")
    if x_reset:
        try:
            target = float(x_reset)
            now = datetime.now(timezone.utc).timestamp()
            # If value looks like a recent epoch (within ±30 days of now)
            # interpret as epoch; otherwise treat as seconds-from-now.
            month_seconds = 30 * 86400.0
            if abs(target - now) < month_seconds and target >= now:
                delta = target - now
            else:
                delta = max(0.0, target)
            if delta > 0:
                return min(delta, _RA_MAX)
        except ValueError:
            pass

    # 4. RFC 9651 RateLimit-Reset (seconds-from-now)
    rl_reset = headers.get("RateLimit-Reset")
    if rl_reset:
        try:
            return max(0.0, min(float(rl_reset), _RA_MAX))
        except ValueError:
            pass

    # Fallback: exponential backoff
    return base_delay * (2 ** attempt)


# ---------------------------------------------------------------------------
# 12. Gateway Orchestrator
# ---------------------------------------------------------------------------

# Budget-cap defaults. These are the ONLY place a budget literal lives; every
# runtime value is read from config ``token_budget`` (see config.json) and
# falls back to these named constants when a key is absent. No budget cap is
# hardcoded at a call site — operators control every cap via config.
DEFAULT_HARD_CAP_USD = 2.00               # fallback total run budget
DEFAULT_SYNTHESIS_ENVELOPE_USD = 2.00     # local budget for doc/spec synthesis
DEFAULT_INSTALLATION_DOC_FLOOR_USD = 1.00 # floor for the terminal install-doc synth
DEFAULT_FANOUT_BUDGET_USD = 1.00          # default $ budget for the fanout tool
DEFAULT_FORCE_LOCAL_BELOW_USD = 0.05      # switch to local model below this
DEFAULT_REFUSE_EST_COST_FRACTION = 0.80   # warn/refuse when est_cost > frac × remaining
DEFAULT_LOW_BUDGET_SKIP_USD = 0.10        # skip optional review / node work below this
# Product-spec characters the requirements reviewer reads
# (``node_throttle.spec_review_product_spec_chars``).
DEFAULT_SPEC_REVIEW_PRODUCT_SPEC_CHARS = 16000
# Requirements characters the architecture review and its rewrite read
# (``node_throttle.spec_review_requirements_chars``).
DEFAULT_SPEC_REVIEW_REQUIREMENTS_CHARS = 120000
# Smallest size, as a fraction of the reviewed document, a review's full
# rewrite may have (``node_throttle.spec_revise_min_size_ratio``).
DEFAULT_SPEC_REVISE_MIN_SIZE_RATIO = 0.8
# Extra architecture rewrites asked for while the written architecture still
# differs from the requirements, in names or in its API contract
# (``node_throttle.spec_contract_rewrite_passes``).
DEFAULT_SPEC_CONTRACT_REWRITE_PASSES = 1
# Extra requirements rewrites asked for while the layering of the stories is
# still wrong (ADR-0019; ``node_throttle.spec_layering_rewrite_passes``), and
# the characters of "Already built" a story's prompts carry
# (``node_throttle.layer_outline_chars``).
DEFAULT_SPEC_LAYERING_REWRITE_PASSES = 2
# Times the requirements are asked again for what the review listed as dropped
# and its rewrite did not restore
# (``node_throttle.spec_dropped_restore_passes``; 0 turns the check off).
DEFAULT_SPEC_DROPPED_RESTORE_PASSES = 1
DEFAULT_LAYER_OUTLINE_CHARS = 6000
# Questions asked about stories that repeat each other's criteria
# (``node_throttle.spec_overlap_passes``; 0 turns the check off), and how alike
# in words two criteria must read for the question to name them first
# (``spec_overlap_similarity_percent``).
DEFAULT_SPEC_OVERLAP_PASSES = 2
DEFAULT_SPEC_OVERLAP_SIMILARITY_PERCENT = 50
# Open questions about one specification drafted in one planning call
# (``node_throttle.spec_questions_per_call``), and how much of the workspace the
# harness reads to draft the answers (``spec_questions_surroundings_chars``).
DEFAULT_SPEC_QUESTIONS_PER_CALL = 20
DEFAULT_SPEC_QUESTIONS_SURROUNDINGS_CHARS = 8000
# Rewrites asked for when the architecture departs from the locked technology
# stack (``node_throttle.architecture_stack_fix_attempts``).
DEFAULT_ARCHITECTURE_STACK_FIX_ATTEMPTS = 1
DEFAULT_MIN_CALL_BUDGET_USD = 0.01        # minimum remaining to attempt a call
# Charging for attempts the provider billed but whose response never reached
# us (token_budget.retry_charge). On by default for read timeouts: those
# tokens are charged to the account whether or not we booked them, and
# booking them at $0 is the one option guaranteed to be wrong. Server errors
# are off by default because a 5xx is usually a refusal before generation.
DEFAULT_RETRY_CHARGE_ENABLED = True
DEFAULT_RETRY_CHARGE_READ_TIMEOUTS = True
DEFAULT_RETRY_CHARGE_SERVER_ERRORS = False
# Cold-start output estimate, used only until the role has produced one
# measured call this session; after that the role's own mean is used.
DEFAULT_RETRY_CHARGE_FALLBACK_OUTPUT_TOKENS = 2000
DEFAULT_PREFETCH_BUDGET_SECONDS_MAX = 10.0  # hard ceiling on LSP prefetch time budget

# Provider retry / backoff resilience defaults. Config-controlled via
# ``llm_dispatch`` (see config.json) — no retry cap is hardcoded at a call site.
DEFAULT_MAX_RETRIES = 5                    # provider retries per dispatch (attempts = N+1)
DEFAULT_RETRY_BASE_DELAY_SECONDS = 1.0     # initial backoff delay
DEFAULT_RETRY_MAX_DELAY_SECONDS = 60.0     # per-attempt backoff ceiling
DEFAULT_RETRY_MAX_TOTAL_SECONDS = 300.0    # cumulative-sleep ceiling before giving up
DEFAULT_EMPTY_CONTENT_RETRIES = 2          # re-dispatches on empty provider content
#: Re-dispatches with REASONING SUPPRESSED after an empty response whose
#: finish_reason is "length" — the model burned its whole output budget on
#: chain-of-thought and emitted nothing. Retrying identically truncates
#: identically (lumina 01a218ef/01a1de12 both died this way on the run's FIRST
#: call), and every role's fallback is its own primary, so "route to fallback"
#: has nowhere to go. Suppressing reasoning hands the whole budget to content.
DEFAULT_EMPTY_TRUNCATION_SUPPRESS_RETRIES = 1
# HTTP request timeouts for LLM calls (generous — a slow reasoning model taking a
# minute+ is NOT a failure; don't misread a working call as a timeout).
DEFAULT_REQUEST_TIMEOUT_SECONDS = 600.0    # BETWEEN-BYTES read timeout, not a deadline
DEFAULT_CONNECT_TIMEOUT_SECONDS = 10.0     # connection-establishment timeout
# Wall-clock ceiling on ONE dispatch attempt, end to end. httpx has no total
# timeout: ``httpx.Timeout(read=...)`` bounds the gap between consecutive
# bytes, so a provider that dribbles keep-alive bytes resets that clock
# forever and the request never fails. lumina 01a16872 sat in one such read
# for 68 MINUTES after its 200 header (20:24:18 -> 21:32:50) with
# request_timeout_seconds=600 in force; the retry that followed succeeded in
# two seconds. Generous by design -- the longest legitimate call in that run
# was 252s -- but finite, because an unbounded dispatch is indistinguishable
# from a dead harness.
DEFAULT_TOTAL_REQUEST_TIMEOUT_SECONDS = 1200.0
# Stall watchdog: dump every thread and task stack once a dispatch has been in
# flight this long. Diagnostic only -- it aborts nothing, so it is safe to set
# well below the total deadline above, and it has to be: the deadline cancels
# the await without saying what the await WAS. 300s sits just above the longest
# legitimate dispatch observed in lumina 01a16872 (252s), so a breach means
# something abnormal rather than something slow. See harness/stall_watchdog.py
# for why asyncio.timeout cannot do this job.
DEFAULT_STALL_WATCHDOG_SECONDS = 300.0
DEFAULT_STALL_WATCHDOG_REPEAT_SECONDS = 300.0
# The GIL-proof backstop (faulthandler.dump_traceback_later), armed only once a
# dispatch is already suspect. Larger than the soft budget on purpose: it is
# for the case where even the watchdog thread can no longer run.
DEFAULT_STALL_WATCHDOG_HARD_SECONDS = 600.0
# Network-stall recovery: on a connect/network error surviving fast retries, wait
# this long and retry the PRIMARY (network issues usually clear in ~a minute)
# before failing over to the fallback model.
DEFAULT_RETRY_NETWORK_COOLOFF_SECONDS = 60.0
DEFAULT_NETWORK_COOLOFF_ATTEMPTS = 1


def resolve_hard_cap_usd(token_budget: dict) -> float:
    """Resolve the run's total budget cap from a ``token_budget`` config dict.

    ``hard_cap_usd`` wins; when absent, ``default_hard_cap_usd`` (also
    config-controlled) applies; only when BOTH are missing does the named
    :data:`DEFAULT_HARD_CAP_USD` constant apply. Centralises the fallback so
    it can never drift between call sites (it previously diverged: config
    shipped 10.0 while ~8 call sites hardcoded 2.00)."""
    tb = token_budget or {}
    val = tb.get("hard_cap_usd")
    if val is None:
        val = tb.get("default_hard_cap_usd", DEFAULT_HARD_CAP_USD)
    try:
        return float(val)
    except (TypeError, ValueError):
        return DEFAULT_HARD_CAP_USD


@dataclass
class GatewayConfig:
    """Runtime configuration for the LLM gateway, parsed from .harness_config.json.

    All model keys default to empty strings. Users must configure model routing
    via .harness_config.json. No default models are bundled.
    """
    planning_primary: str = ""
    planning_mode: str = "thinking_max"
    planning_fallback: str = ""
    # Per-variant thinking mode for the fallback path. Defaults to the
    # primary's mode when unset (legacy semantics: one mode for both).
    planning_fallback_mode: str = ""
    patching_primary: str = ""
    patching_mode: str = "non_thinking"
    # Patching now supports a fallback model (added in the configure-page
    # overhaul). Empty primary stays disabled by ``_REQUIRED_ROUTING_FIELDS``.
    patching_fallback: str = ""
    patching_fallback_mode: str = ""
    repair_primary: str = ""
    repair_fallback: str = ""
    repair_mode: str = "thinking"
    repair_fallback_mode: str = ""
    # Doc reviewer — fully independent of code reviewer. Empty primary == disabled.
    doc_reviewer_primary: str = ""
    doc_reviewer_mode: str = "thinking"
    doc_reviewer_fallback: str = ""
    doc_reviewer_fallback_mode: str = ""
    max_doc_review_cycles: int = 1
    # Code reviewer — fully independent of doc reviewer. Empty primary == disabled.
    code_reviewer_primary: str = ""
    code_reviewer_mode: str = "thinking"
    code_reviewer_fallback: str = ""
    code_reviewer_fallback_mode: str = ""
    max_code_review_cycles: int = 1
    # Requirement gap-fill (P2). decomposition_primary is defaulted to
    # planning_primary at load when left empty, so gap-fill generation always
    # resolves to a model without extra config. decomposition_reviewer_primary
    # empty == the review pass is skipped (like doc/code reviewer).
    decomposition_primary: str = ""
    decomposition_mode: str = "thinking"
    decomposition_fallback: str = ""
    decomposition_fallback_mode: str = ""
    decomposition_reviewer_primary: str = ""
    decomposition_reviewer_mode: str = "non_thinking"
    decomposition_reviewer_fallback: str = ""
    decomposition_reviewer_fallback_mode: str = ""
    # Hard ceiling on gap-fill draft→append→reconcile cycles before the
    # router falls through to the P1 fail-fast END. Clamped [1, 5] at load.
    max_requirement_gap_fill_cycles: int = 2
    # Hard ceiling on rounds of the discovery interview loop. Without this,
    # a confused user (or hostile LLM) can loop indefinitely on follow-up
    # questions, burning budget. Clamped to [1, 30] at config load.
    max_discovery_iterations: int = 10
    # Hard ceiling on build → repair → compile retries after the initial
    # patching pass. After this many failed repair attempts the router
    # diverts to HITL instead of looping forever. Clamped to [1, 10] at
    # config load. Wired from node_throttle.max_patch_repair_iterations.
    # Default raised from 3 → 5: empirically the TaskDispatcher-shaped
    # multi-error tasks need >3 iterations to converge even when each
    # iteration lands real patches (see A5 in the post-mortem). The
    # speculative path also consumes part of this budget, so 3 leaves no
    # headroom for actual repair when speculative ends up salvaging.
    max_patch_repair_iterations: int = 5
    # Hard ceiling on consecutive repair rounds where the per-round
    # reflection LLM verdicts DISTRACTION or REGRESSION. The existing
    # ``max_patch_repair_iterations`` / ``no_progress_repairs`` gate
    # resets on any fingerprint-set shrinkage; an LLM that oscillates
    # the failing set (6 → 4 → 6 → 4) never trips it, because each
    # shrinkage credits the round as progress. This counter listens to
    # the reflection verdict directly: when the judgment says the
    # repair LLM isn't touching the real blocker N rounds in a row,
    # the router escalates to HITL. Clamped to [1, 10] at config load.
    max_consecutive_distraction_rounds: int = 3
    # Wired from node_throttle.repair_thinking_after_rounds: repair rounds the
    # same failure may outlive before repair_fallback (and its mode) is used.
    # 0 leaves only the cheap-shot count.
    repair_thinking_after_rounds: int = 2
    # Wired from node_throttle.judge_source_chars: how much of the failing
    # files the repair reflection judge is shown. 0 shows none.
    judge_source_chars: int = 16000
    # How many RELATED FILES the repair reflection prompt may name as
    # grounded-but-undiagnosed (``graph._related_files_evidence``).
    #
    # The judge may only name files the diagnostics name plus these, so this
    # is the width of the only window it has onto a defect that sits one hop
    # away. Three sources now compete for the slots — the route the failure
    # exercised, the failing files' imports, and the pytest fixture chain —
    # where there used to be one, which is why the number is operator-
    # visible rather than a literal in the call. Too small and the real file
    # is crowded out (lumina 01a21929 named a schema for eleven verdicts
    # while the defects sat in two files it could not see); too large and
    # the judge is invited to shop around instead of localising.
    # Clamped [1, 24].
    max_related_evidence_files: int = 6
    # Bug B (2026-07-04) — low-signal-verdict circuit breaker. Ticked
    # whenever the reflection judge falls back to the "insufficient
    # data — no diagnostic locations available" sentinel, regardless of
    # the verdict word. When it saturates this cap ``route_after_compiler``
    # escalates to HITL — the judge has been unable to ground on the
    # failing diagnostic for that many rounds, so the repair LLM is
    # patching without a target. Session 54f4eaf2 (ciod) hit 21
    # consecutive low-signal PROGRESS verdicts before external kill;
    # this cap catches the same pattern in ~5. Clamped [1, 20].
    max_consecutive_low_signal_rounds: int = 5
    # Patcher-blocked circuit breaker (lumina run 01a21db1, 2026-11-27).
    # Ticked when a repair round emitted patches and the PATCHER refused
    # every one of them — an ambiguous SEARCH anchor, a search miss, a
    # denied path. Such a round changed zero bytes for a reason that has
    # nothing to do with the repair LLM's direction, so it must NOT tick
    # ``max_consecutive_distraction_rounds``: in run 01a21db1 three
    # rejected patches on one file (alias-pair @router decorators make
    # every anchor ambiguous) drove the distraction counter to 3, which
    # forced UNSATISFIABLE_TEST on two CORRECT acceptance tests over the
    # production-fault veto's 7 refusals, the harness's own
    # ``triage_test_bug=False`` and the model declining four times.
    # This counter bounds the hold so a permanently unpatchable file
    # cannot spin forever: once it saturates, normal distraction
    # escalation resumes. Clamped [1, 20].
    max_consecutive_patcher_blocked_rounds: int = 3
    # Multiplier for the router's hard total-iteration ceiling. Combined
    # with ``max_patch_repair_iterations``, sets the absolute cap on
    # total repair rounds per compile phase — the tripwire for
    # fingerprint-churn loops where each round technically resolves one
    # fingerprint but introduces a new one of equal weight, so
    # ``no_progress_repairs`` never trips. Default 4 gives a 3-round
    # primary loop 12 rounds of headroom, enough for a cascading
    # prod-smoke fix (ciod session 523e86a7 needed 9 rounds to converge
    # cleanly on genuine per-round progress). Clamped [1, 20]: floor 1
    # makes the hard ceiling equal to the primary limit; ceiling 20
    # keeps a max_iterations=10 config from running to 200+ rounds.
    total_hard_cap_multiplier: int = 4
    # Phase G — end-of-session regression repair cap. Caps the
    # repair → recompile loop the harness runs after security_scan
    # passes but before deployment. Read by
    # ``route_after_end_of_session_regression`` in harness/graph.py.
    max_end_of_session_regression_cycles: int = 3
    # Phase J — end-of-session repair authority. The default per-batch
    # repair shows the LLM up to 12 diagnostic-file slices + 50 inventory
    # files; at the EoS regression a security-scan repair may have
    # touched shared utilities so the failing test set can implicate
    # many more files. Raising the caps gives the senior reasoning model
    # enough surface to spot a cross-file cascade. Wired by
    # ``_repair_file_caps`` in harness/graph.py.
    end_of_session_repair_diagnostic_cap: int = 30
    end_of_session_repair_inventory_cap: int = 150
    # Phase J — when True, EoS regression repair jumps straight to the
    # reasoning model on the first attempt rather than burning
    # cheap-model rounds first. Off to fall back to the cycle-driven
    # escalation rule (escalates only on the LAST attempt before HITL).
    end_of_session_force_reasoning_model: bool = True
    # Router tripwires promoted from hard-coded constants in
    # ``harness/graph.py::route_after_repair`` on 2026-07-06 (session
    # celery-cascade). Each caps a specific loop-fixation pattern:
    #  * ``stuck_target_limit`` — router routes to HITL as soon as ANY
    #    single file has failed to accept a REPLACE_BLOCK this many
    #    times (default 3). Catches the "keep patching the same broken
    #    anchor" loop.
    #  * ``generic_no_progress_limit`` — hard cap on consecutive
    #    zero-patch repair rounds EVEN when autofix is enabled
    #    (default 5). Autofix normally bypasses the primary iteration
    #    limit; this tripwire prevents that bypass from becoming
    #    infinite.
    #  * ``same_missing_dep_limit`` — router escalates when the SAME
    #    MISSING_DEP symbol repeats consecutively (default 3). Catches
    #    the "missing tool the manifest can't install" case (e.g.
    #    ``pip`` itself against buildpack-deps:bookworm — 21+ attempts
    #    observed in session 083770ac before external kill).
    stuck_target_limit: int = 3
    generic_no_progress_limit: int = 5
    same_missing_dep_limit: int = 3
    # Security-scan tripwire promoted from
    # ``harness/security.py::_HARD_SECURITY_CEILING_MULTIPLIER`` on
    # 2026-07-06. Absolute ceiling on security-repair rounds =
    # ``max_sec_attempts × hard_security_ceiling_multiplier`` (default
    # 3 → 3× the primary sec-attempt cap).
    hard_security_ceiling_multiplier: int = 3
    # Fanout defaults promoted from ``harness/fanout.py`` constants on
    # 2026-07-06. ``fanout_max_concurrency`` caps parallel workers in
    # ``run_fanout_tasks``; ``fanout_timeout_seconds`` is the per-task
    # wall-clock cutoff before individual workers are cancelled.
    fanout_max_concurrency: int = 8
    fanout_timeout_seconds: float = 180.0
    ollama_local_model: str = ""
    ollama_local_backup: str = ""
    force_local_only: bool = False
    hard_cap_usd: float = 2.00
    # Budget caps promoted from hardcoded literals (2026-08-17) so operators
    # control every cap via config ``token_budget`` / ``token_budget.gates``.
    # Defaults mirror the historical literals — behaviour is unchanged unless
    # the operator overrides. See config.json and :func:`resolve_hard_cap_usd`.
    default_hard_cap_usd: float = DEFAULT_HARD_CAP_USD
    synthesis_envelope_usd: float = DEFAULT_SYNTHESIS_ENVELOPE_USD
    installation_doc_floor_usd: float = DEFAULT_INSTALLATION_DOC_FLOOR_USD
    fanout_default_budget_usd: float = DEFAULT_FANOUT_BUDGET_USD
    force_local_below_usd: float = DEFAULT_FORCE_LOCAL_BELOW_USD
    refuse_if_est_cost_fraction_over: float = DEFAULT_REFUSE_EST_COST_FRACTION
    low_budget_skip_usd: float = DEFAULT_LOW_BUDGET_SKIP_USD
    min_call_budget_usd: float = DEFAULT_MIN_CALL_BUDGET_USD
    # token_budget.retry_charge — see _charge_unread_attempt. Kept as a dict
    # rather than four flat fields because it is read in exactly one place
    # and grows per failure class; the keys are enabled,
    # charge_read_timeouts, charge_server_errors, fallback_output_tokens.
    retry_charge: dict[str, Any] = field(default_factory=dict)
    # Optional per-stage soft budget allocation (C4 scaffold). Maps
    # NodeRole values to target fractions of hard_cap_usd. Today only
    # surfaces warnings when a stage exceeds its share; hard enforcement
    # is a follow-up. Empty dict = no per-stage warnings.
    stages: dict[str, float] = field(default_factory=dict)
    # Observability flag: when true, every LLM dispatch (across ALL roles)
    # writes its input messages + response to
    # ~/.harness/debug/<sid>_<seqno>_<role>_<model>.txt for ground-truth
    # debugging and post-mortem analysis. Wired from debug.dump_llm_calls
    # in config.json. The legacy debug.dump_repair_prompts flag is honoured
    # as an alias for backwards compatibility (see load_gateway_config).
    dump_llm_calls: bool = False
    # Cap on the number of .txt files kept under ~/.harness/debug. Oldest
    # (by mtime) are pruned on each write once exceeded. 0 disables pruning.
    # Wired from debug.dump_max_files in config.json. 5000 keeps roughly
    # the last 250 runs at ~20 dispatches/run, fitting easily in <100 MB.
    dump_max_files: int = 5000
    # ADR-0008 action item 2: emit one spec_region_usage event per dispatch
    # reporting whether the response reproduced anything unique to the
    # anchored spec region. Wired from debug.measure_spec_usage. Observation
    # only — it never alters a prompt, a response, or routing.
    measure_spec_usage: bool = False
    # ADR-0008 item 3: narrow the anchored spec region to the stories in
    # scope for the call. Wired from planning.scoped_spec_context. Applied to
    # repair_node only for now — run12 measured repair using the region on 0
    # of 24 dispatches and patching on 2 of 13, so patching waits until its
    # slice is shown to contain what it was measured using.
    scoped_spec_context: bool = False
    # B5: when true, the patcher rejects REPLACE_BLOCK / DELETE_BLOCK /
    # INSERT_AT_BLOCK against any file the LLM has not yet been shown this
    # turn (via pre-flight injection, READ_FILE resolution, or the patcher's
    # closest-match window). Mirrors Claude Code's Read-before-Edit
    # invariant. Default true: blind REPLACE_BLOCK on an unread file is the
    # most common patch-failure mode for web-app builds (lots of small
    # files), so the gate is on out of the box. Operators who depend on
    # the lax mode can set ``patcher.enforce_read_before_edit: false`` in
    # config.json. Drift detection (per-file sha256 comparison) runs
    # unconditionally whenever the host has recorded a hash for the file.
    enforce_read_before_edit: bool = True
    # B6: when true, providers that support native function/tool calling
    # (Anthropic Messages API, OpenAI / DeepSeek / Ollama OpenAI-compat)
    # pass the PATCH_TOOLS schema (see harness/tool_schemas.py) as
    # ``tools=...`` on their chat_completion call, and parse ``tool_use`` /
    # ``tool_calls`` responses into ``LLMResponse.tool_calls``. The
    # patching/repair nodes translate each tool call to a PatchBlock and
    # feed the existing apply pipeline. Falls back to text DSL parsing on
    # providers that don't support tool-use. Default true: native tool-use
    # also unlocks the read-only retrieval tools (grep/glob/list_dir/
    # find_symbol/file_outline/semantic_search/git_blame/git_log). Set
    # patcher.use_structured_tools=false to force the legacy text DSL.
    use_structured_tools: bool = True
    context_window_threshold_pct: float = 0.85
    # Provider retry / backoff resilience — config-controlled via llm_dispatch
    # (2026-08-17); previously these were hardcoded defaults with no config key.
    max_retries: int = DEFAULT_MAX_RETRIES
    base_delay: float = DEFAULT_RETRY_BASE_DELAY_SECONDS
    retry_max_delay_seconds: float = DEFAULT_RETRY_MAX_DELAY_SECONDS
    retry_max_total_seconds: float = DEFAULT_RETRY_MAX_TOTAL_SECONDS
    empty_content_retries: int = DEFAULT_EMPTY_CONTENT_RETRIES
    empty_truncation_suppress_retries: int = (
        DEFAULT_EMPTY_TRUNCATION_SUPPRESS_RETRIES
    )
    # Per-call HTTP timeouts (config-controlled; previously hardcoded 300/10 at
    # the httpx client). request_timeout_per_role overrides request_timeout_seconds
    # for specific roles — e.g. give patching the largest read budget.
    request_timeout_seconds: float = DEFAULT_REQUEST_TIMEOUT_SECONDS
    connect_timeout_seconds: float = DEFAULT_CONNECT_TIMEOUT_SECONDS
    request_timeout_per_role: dict[str, float] = field(default_factory=dict)
    # Total wall-clock ceiling per dispatch ATTEMPT (see
    # DEFAULT_TOTAL_REQUEST_TIMEOUT_SECONDS). request_timeout_seconds cannot
    # serve this role: it is a between-bytes timeout, not a deadline.
    total_request_timeout_seconds: float = DEFAULT_TOTAL_REQUEST_TIMEOUT_SECONDS
    total_request_timeout_per_role: dict[str, float] = field(default_factory=dict)
    # Stall diagnostics (see DEFAULT_STALL_WATCHDOG_SECONDS). 0 disables.
    stall_watchdog_seconds: float = DEFAULT_STALL_WATCHDOG_SECONDS
    # Per-role override of stall_watchdog_seconds; 0 turns the watch off for
    # that role. A reasoning call on the planning role routinely runs past
    # the global 300s (median 191s, p99 506s across the debug dumps), and an
    # ERROR with a thread dump on a healthy call teaches operators to ignore
    # the watchdog (lumina 01a255c8, a spec-check call).
    stall_watchdog_seconds_per_role: dict[str, float] = field(default_factory=dict)
    stall_watchdog_repeat_seconds: float = DEFAULT_STALL_WATCHDOG_REPEAT_SECONDS
    stall_watchdog_hard_seconds: float = DEFAULT_STALL_WATCHDOG_HARD_SECONDS
    # Network-stall recovery + timeout failover.
    retry_network_cooloff_seconds: float = DEFAULT_RETRY_NETWORK_COOLOFF_SECONDS
    network_cooloff_attempts: int = DEFAULT_NETWORK_COOLOFF_ATTEMPTS
    fallback_on_timeout: bool = True
    # TLS: set to a CA bundle path (str) for corporate proxies, or False to
    # disable verification in air-gapped envs (not recommended for production).
    ssl_verify: Union[bool, str] = True
    # Per-call max_tokens ceiling. Used by Gateway._max_tokens_for(role).
    # max_tokens_default is the fallback when a role isn't listed in
    # max_tokens_per_role. Provided ints are clamped to [256, 32768] in
    # validate_config_strict. ``None`` means "no limit" — the gateway
    # omits the ``max_tokens`` kwarg from the provider call and lets the
    # provider's own per-request output cap take over. A blank per-role
    # entry overrides the default with "no limit" (it does NOT inherit
    # max_tokens_default); a missing per-role entry inherits the default.
    # For reasoning-mode models (deepseek-v4-pro) the ceiling is shared
    # between the hidden thinking trace and the visible content — bumping
    # repair to 8192 is the recommended baseline so the thinking trace +
    # patch blocks both fit.
    max_tokens_default: Optional[int] = None
    max_tokens_per_role: dict[str, Optional[int]] = field(default_factory=dict)
    # Prompt caching master switch. When True (default) and the selected
    # model carries ``supports_cache=True``, the gateway emits provider-
    # specific cache directives:
    #   - Anthropic: rewrites the system block to list-of-blocks form with
    #     ``cache_control: {"type": "ephemeral"}``; marks the first user
    #     message as a second breakpoint when it exceeds ~1024 tokens.
    #   - OpenAI / DeepSeek: nothing on the wire (server-side auto-cache);
    #     the prefix-stability hasher reports drift so we notice when an
    #     immutable prefix accidentally mutates and silently kills the
    #     cache hit.
    # Flip to False in ~/.harness/config.json (llm_dispatch.prompt_cache_enabled)
    # to fall back to the legacy string-form system payload — single-flag
    # rollback if any provider rejects the cache directives.
    prompt_cache_enabled: bool = True
    # Four cheap, opt-out LLM-judgment calls added on top of the deterministic
    # routers / autofix dispatcher. Each is on by default with an individual
    # kill switch, wired from the ``llm_judgment`` section of config.json:
    #   hitl_escalation_summary  — one-paragraph operator briefing emitted by
    #     human_intervention_node when a loop-stuck tripwire fires (replaces
    #     the bare trigger string).
    #   patcher_rejection_diagnosis — diagnoses why prior patches were
    #     rejected (allowlist miss vs stale context vs wrong file) and
    #     prepends actionable advice to the next repair prompt.
    #   preflight_autofix_judgment — on the first MISSING_DEP / DEP_RESOLUTION
    #     iteration, classifies each unique missing symbol as
    #     "manifest-fixable" vs "sandbox/toolchain mismatch" so futile
    #     autofix cycles are skipped and HITL is reached one round sooner.
    #   discovery_saturation_check — after each discovery round past the
    #     first, asks "given current answers + workspace evidence, is this
    #     section saturated?" and short-circuits the interview if yes.
    # All four reuse the repair role (cheap model + thinking-mode policy).
    # Disable any single one by setting llm_judgment.<name>: false; disable
    # the whole set by omitting the section and the repair_primary model
    # (the helper short-circuits when no model is routed).
    llm_judgment_hitl_escalation_summary: bool = True
    llm_judgment_patcher_rejection_diagnosis: bool = True
    llm_judgment_preflight_autofix: bool = True
    llm_judgment_discovery_saturation: bool = True
    # Phase 2.2 — per-round reflection. After each repair iteration
    # (from total_repairs >= 2 onward, when there's a prior round to
    # evaluate), a cheap LLM judges whether the previous round's patches
    # actually addressed the highest-priority error. If not, it names
    # the real blocker and injects that as a system message for the
    # current round's repair LLM. ~$0.001 per round. Off by setting
    # llm_judgment.repair_reflection=false.
    llm_judgment_repair_reflection: bool = True
    # Repair-history condenser. Once the repair loop passes the prune
    # threshold, the dropped mid-history is folded into a one-message
    # LLM-written digest instead of being silently deleted, so later
    # rounds keep "what was tried / what's a dead end" without replaying
    # 15-20k-char emissions. Incremental (only newly-dropped turns are
    # summarized each round, ~$0.001) and fail-open to the plain prune.
    # Off by setting llm_judgment.repair_history_condense=false.
    llm_judgment_repair_history_condense: bool = True
    # Phase 4 — emit a structured JSON block of every diagnostic in the
    # repair prompt alongside the markdown summary, so the LLM has the
    # raw data and can override the harness's cascade ranking if it
    # disagrees. Capped at 25 items inside the formatter to bound token
    # cost. Off by setting repair_structured_diagnostic_payload=false in
    # config to fall back to markdown-only.
    repair_structured_diagnostic_payload: bool = True
    # How much of a FAILING test file the repair prompt embeds.
    #
    # The default fix is in production code, so what repair needs from a
    # failing test (it reads the whole file when it means to edit it)
    # is the failing assertion and enough context to read it — not the file.
    # lumina 01a21929 embedded 236 lines of ``test_birthday_contract.py``
    # (11,509 chars) and 3,248 more of its property sibling on EVERY round,
    # on the billed path, because the judge kept naming the failing line and
    # a judge-named file is promoted to a full read. That promotion was
    # written for production files the LLM must compose a REPLACE_BLOCK
    # against; for a file it rarely needs to touch it is mostly cost. Across 314
    # repair dispatches the test bodies were ~18k chars of a ~45k billed
    # message, while repair asked for one of those tests only 16 times in 197
    # READ_FILE pulls — it wants the production code, not these.
    #
    # ``head_lines`` keeps the top of the file (imports, module docstring,
    # module-level fixtures) so the assertion is readable in context;
    # ``window_radius`` is the number of lines kept either side of each
    # diagnostic line. Set head_lines=0 and window_radius=0 to fall back to
    # the ordinary preflight truncation. Clamped [0, 500] and [0, 500].
    repair_guarded_test_window_head_lines: int = 40
    repair_guarded_test_window_radius: int = 25
    # ADR-0010 step 4 — repair may edit a test, under review
    # (harness/test_edit_review.py). Two bounds on that review:
    #
    #   repair_test_edit_max_files_per_round  test files one repair
    #                                         iteration may edit, [1, 50];
    #                                         the excess is refused
    #   repair_test_edit_max_diff_chars       largest per-file diff the
    #                                         reviewer is asked to judge,
    #                                         [1000, 200000]; a larger edit
    #                                         is refused, not truncated
    #   repair_test_edit_max_report_chars     how much of the file's current
    #                                         failure the reviewer sees,
    #                                         [0, 20000]
    repair_test_edit_max_files_per_round: int = 3
    repair_test_edit_max_diff_chars: int = 12000
    repair_test_edit_max_report_chars: int = 2000
    # ADR-0010 step 2 — the ``run_tests`` tool in repair's in-round tool
    # loop. Until it existed the model could edit and read and nothing
    # else: a patch was a guess the next full outer cycle checked, and run
    # 01a21db1 spent 176 repair dispatches on about 13 rounds looping
    # blind. With it the model runs named pytest selectors in the sandbox,
    # either against the workspace or against the edits it put in the same
    # turn (a trial, rolled back afterwards). See harness/test_experiment.py.
    #
    #   repair_run_tests_tool                 master switch
    #   repair_run_tests_max_per_round        sandbox runs per repair
    #                                         iteration, [0, 20]; 0 also
    #                                         withholds the tool
    #   repair_run_tests_max_selectors        selectors per call, [1, 50]
    #   repair_run_tests_timeout_seconds      sandbox timeout for one run,
    #                                         [10, 1800]
    #   repair_run_tests_max_output_chars     failure output returned to
    #                                         the model, [500, 40000]
    #   repair_run_tests_trial_edits          allow run_tests alongside
    #                                         edit calls (apply, run, undo)
    #   repair_run_tests_accept_passing_trial a trial whose selected tests
    #                                         all pass ends the tool loop
    #                                         with its edits as the answer,
    #                                         instead of asking the model
    #                                         to emit them a second time
    repair_run_tests_tool: bool = True
    repair_run_tests_max_per_round: int = 4
    repair_run_tests_max_selectors: int = 10
    repair_run_tests_timeout_seconds: int = 120
    repair_run_tests_max_output_chars: int = 6000
    repair_run_tests_trial_edits: bool = True
    repair_run_tests_accept_passing_trial: bool = True
    # Characters of file content the preflight "## Current Content of Files
    # You Need to Edit" section may spend before it starts omitting files.
    #
    # Shared by patching_node, test_generation_node and repair_node. Omitted
    # files are NAMED, with an instruction to emit READ_FILE before patching
    # them — so this number does not bound work, it decides whether the work
    # happens in this dispatch or the next one.
    #
    # That is why it was mispriced. lumina 01a21929 overflowed it in 294 of
    # 314 repair dumps (94%), naming a dozen production files each time, and
    # the model obeyed with 197 READ_FILE pulls across 74 rounds — 4.2
    # dispatches per round. One pull costs a whole dispatch, ~18k effective
    # tokens once the 80%-cached prefix is re-read, against ~6k tokens for
    # the entire old 24,000-char budget. Spending more here to avoid even one
    # round trip is roughly 3:1 in its favour. Clamped [4000, 400000].
    preflight_section_char_cap: int = 48000
    # How much of the product specification the requirements reviewer (and the
    # revise pass after it) reads when looking for dropped requirements. The
    # head holds the vision and functional requirements. Clamped
    # [1000, 400000].
    spec_review_product_spec_chars: int = DEFAULT_SPEC_REVIEW_PRODUCT_SPEC_CHARS
    # How much of SPEC_REQUIREMENTS.md the architecture review, and its
    # rewrite, read. Past it the story text is cut, never the assumptions or
    # the ``Checked by hand`` table. Clamped [4000, 400000].
    spec_review_requirements_chars: int = DEFAULT_SPEC_REVIEW_REQUIREMENTS_CHARS
    # A review's rewrite of a whole specification that is smaller than this
    # fraction of the original is not written. Clamped [0.0, 1.0].
    spec_revise_min_size_ratio: float = DEFAULT_SPEC_REVISE_MIN_SIZE_RATIO
    # Extra rewrites of the architecture, after the review's own, while it
    # still lacks error codes, settings, fields or values the requirements
    # name. 0 only reports them. Clamped [0, 3].
    spec_contract_rewrite_passes: int = DEFAULT_SPEC_CONTRACT_REWRITE_PASSES
    # Extra rewrites of the requirements, after the review's own, while the
    # epics, features and stories are not layered foundation, interface,
    # experience (ADR-0019). 0 only reports. Clamped [0, 3].
    spec_layering_rewrite_passes: int = DEFAULT_SPEC_LAYERING_REWRITE_PASSES
    # Rewrites of the requirements asked for while something the review listed
    # as dropped is still missing after its own rewrite. 0 does not check.
    # Clamped [0, 3].
    spec_dropped_restore_passes: int = DEFAULT_SPEC_DROPPED_RESTORE_PASSES
    # Characters of the files already built that a story's prompts list, so it
    # edits them instead of writing a second copy. 0 lists none. Clamped
    # [0, 60000].
    layer_outline_chars: int = DEFAULT_LAYER_OUTLINE_CHARS
    # Passes of the check for stories that repeat each other's acceptance
    # criteria, run on the requirements before they are reviewed and built
    # from. 0 turns it off. Clamped [0, 3].
    spec_overlap_passes: int = DEFAULT_SPEC_OVERLAP_PASSES
    # How much of two criteria's wording must be the same (percent of the words
    # either states) for the check to name the pair first. Clamped [0, 100].
    spec_overlap_similarity_percent: int = DEFAULT_SPEC_OVERLAP_SIMILARITY_PERCENT
    # Questions about one specification answered before it is final (by the
    # harness, or by a person with --spec-discovery true). 0 turns it off.
    # Clamped [0, 60].
    spec_questions_per_call: int = DEFAULT_SPEC_QUESTIONS_PER_CALL
    # ``security.diff_approval_required``: a person approves every patch.
    diff_approval_required: bool = False
    # Characters of the workspace (stack, files, manifests) read to draft
    # those answers. Clamped [0, 100000].
    spec_questions_surroundings_chars: int = DEFAULT_SPEC_QUESTIONS_SURROUNDINGS_CHARS
    # How many times the architecture step asks for a rewrite when its
    # document departs from the locked technology stack (core_languages).
    # 0 = fail at once. Clamped [0, 5].
    architecture_stack_fix_attempts: int = DEFAULT_ARCHITECTURE_STACK_FIX_ATTEMPTS
    # Sixth touchpoint (added alongside the saturation check): on each
    # discovery follow-up round, picks the 3-5 sectors most worth
    # re-auditing this round and splices them into the prompt's
    # ``{FOCUS_SECTORS_BLOCK}`` slot. Saturation decides whether to keep
    # going; focus decides what to ask about next. Off by setting
    # llm_judgment.discovery_followup_focus=false — the follow-up prompt
    # then asks across every sector exactly as before.
    llm_judgment_discovery_followup_focus: bool = True
    # Fifth judgment touchpoint: one-sentence summary prefacing the
    # deterministic access-hint paragraph printed at exit by
    # installation_doc_node. Adds context the deterministic renderer
    # can't ("This is a Next.js storefront with a Stripe checkout flow
    # — open http://localhost:3000 and sign in as admin@example.com")
    # on top of the always-emitted URL/CLI hints. Off by setting
    # llm_judgment.app_usage_guide=false.
    llm_judgment_app_usage_guide: bool = True


# Filename pattern for universal LLM dumps written by Gateway._dump_llm_call_to_disk.
# Sequence-numbered, role-tagged, model-tagged so analysis tools can filter/sort.
_LLM_DUMP_GLOB_PREFIX = ""  # all .txt files in ~/.harness/debug are candidates


def _prune_debug_dumps(debug_dir: str, cap: int) -> None:
    """Keep ``debug_dir`` under ``cap`` files by deleting oldest entries.

    Operates on every ``.txt`` file in the directory — both the universal
    dumps and any legacy ``repair_<sid>_<iter>.txt`` files from prior
    sessions. Best-effort: silent on EPERM / file-races.
    """
    try:
        entries: list[tuple[float, str]] = []
        with os.scandir(debug_dir) as it:
            for ent in it:
                if not ent.is_file():
                    continue
                if not ent.name.endswith(".txt"):
                    continue
                try:
                    entries.append((ent.stat().st_mtime, ent.path))
                except OSError:
                    continue
        if len(entries) <= cap:
            return
        entries.sort()  # oldest first
        excess = len(entries) - cap
        for _, path in entries[:excess]:
            try:
                os.remove(path)
            except OSError:
                continue
    except FileNotFoundError:
        return


def _is_strict_tool_rejection(exc: BaseException) -> bool:
    """True when a provider refused the request because a tool was marked
    ``strict``.

    Same reasoning as :func:`_is_forced_tool_choice_rejection`: strict
    support is uneven and undocumented across the backends a user may
    route to, so the recovery cannot depend on knowing in advance which
    models have it. Matches a 4xx whose body names strict mode or the
    closed-schema requirement it implies.
    """
    resp = getattr(exc, "response", None)
    if getattr(resp, "status_code", None) not in (400, 422):
        return False
    try:
        body = (resp.text or "")[:4000].lower()
    except Exception:  # noqa: BLE001 — a body we cannot read is not a match
        return False
    return "strict" in body or "additionalproperties" in body


def _is_forced_tool_choice_rejection(exc: BaseException) -> bool:
    """True when a provider refused the request *because of* a compelled
    ``tool_choice``, as opposed to any other 400.

    Deliberately phrasing-agnostic: providers word this differently and
    new ones will word it differently again.

        DeepSeek   "Thinking mode does not support this tool_choice"
        Anthropic  'tool_choice: type "tool" and "any" are not supported
                    for this model.'

    The common factor is a 4xx whose body names ``tool_choice``, which is
    specific enough not to swallow unrelated 400s (a malformed message
    array, an oversized request) and general enough to catch a provider
    nobody here has tested. A false positive costs one redundant retry
    with ``auto``; a false negative costs the whole dispatch.
    """
    resp = getattr(exc, "response", None)
    if getattr(resp, "status_code", None) not in (400, 422):
        return False
    try:
        body = (resp.text or "")[:4000].lower()
    except Exception:  # noqa: BLE001 — a body we cannot read is not a match
        return False
    return "tool_choice" in body


class Gateway:
    """
    Central orchestrator for model-agnostic LLM dispatching.

    Responsibilities:
        - Route calls to the correct provider based on NodeRole and config.
        - Enforce token budget (rejects calls when budget_remaining_usd <= 0).
        - Apply prefix caching anchor at messages[0].
        - Run pre-flight context window guardrail checks.
        - Aggregate token usage into the LangGraph state token_tracker.
        - Handle retry with exponential backoff.
    """

    def __init__(self, config: GatewayConfig):
        self.config = config
        # Provider cache: lazily instantiated per unique model_key
        self._providers: dict[str, BaseLLM] = {}
        # Models observed this session to refuse a COMPELLED tool_choice,
        # keyed by (model_key, thinking). Teane is model-agnostic — users
        # route whatever they like, including models that did not exist
        # when this code was written — so a hand-maintained capability
        # catalogue can never be complete, and every gap would be a hard
        # 400 on a paid dispatch. The catalogue flags on ModelSpec are an
        # optimisation that skips the doomed first call for models we
        # already know about; THIS set is the correctness mechanism, and
        # it learns from any provider, known or not. In-memory only: a
        # restart re-learns at a cost of one downgraded call.
        self._forced_tool_choice_unsupported: set[tuple[str, bool]] = set()
        # Consecutive in-place infrastructure recoveries (ADR-0011); reset by the
        # first dispatch that succeeds, so only an outage that keeps coming back
        # ends in a suspend.
        self._infra_recoveries = 0
        # Same mechanism for strict-mode tools, keyed by model_key alone —
        # strict support is a property of the model, not of thinking mode.
        self._strict_tools_unsupported: set[str] = set()
        # Spend that the provider billed us for but that no usage block ever
        # described, carried until the next dispatch can deduct it from the
        # caller's budget. See _charge_unread_attempt: a read timeout does
        # not stop the server generating, so the tokens are charged whether
        # or not we ever see the response. Before 2026-11-05 every such
        # attempt was booked at $0, which made an exhausted-retry dispatch
        # look free and let the real account drain while the harness
        # reported budget to spare.
        self._unread_attempt_debt_usd: float = 0.0
        # 429/503 circuit breaker (P1.9). When too many rate-limit / server
        # failures pile up in a short window, fall the next call back to
        # local Ollama instead of burning retries with no chance of
        # success. Kept in-memory only — resets when the process restarts.
        #
        # 2026-07-10 fix: per-provider tracking. Session 44c5e194 exposed
        # a real bug — Google Gemini free-tier 429s tripped a GLOBAL
        # circuit, diverting the NEXT Deepseek dispatch (patching) to
        # Ollama even though Deepseek's own rate-limit was healthy.
        # Ollama's 32K context couldn't hold the 56K prompt → hard crash.
        # Splitting per-provider means a Google rate-limit no longer
        # burns a healthy Deepseek call.
        from collections import defaultdict as _defaultdict
        from collections import deque as _deque
        self._rate_limit_failures: "dict[str, _deque[float]]" = (
            _defaultdict(lambda: _deque(maxlen=64))
        )
        self._circuit_window_seconds: float = 300.0   # 5-minute rolling window
        self._circuit_failure_threshold: int = 3       # open after 3 hits in-window
        # Per-provider open-until timestamps; 0 (or missing) = closed.
        self._circuit_open_until: "dict[str, float]" = _defaultdict(float)
        # Per-call dump counters (one monotonic seqno per session). asyncio.Lock
        # serializes increment so concurrent dispatches from speculative
        # variants get distinct filenames.
        import asyncio as _asyncio
        from itertools import count as _count
        self._dump_seqnos: dict[str, "_count[int]"] = {}
        self._dump_seqno_lock = _asyncio.Lock()
        # Defer the count() factory so the iter is created on first use
        self._count_factory = _count
        # Prefix-stability tracker. Maps (session_id, role) → last hash of
        # the first N "should be stable" messages. When the hash changes
        # between consecutive calls for the same key, we log a warning +
        # emit a ``cache_prefix_drift`` event so we can trace which graph
        # node accidentally mutated an immutable preamble (timestamps in
        # the planning blueprint, file mtimes in READ_FILE results, etc.).
        # Bounded in size: cleared when the gateway closes; in-memory only
        # so it doesn't survive process restarts (no value in resuming it).
        self._prefix_hashes: dict[tuple[str, str], str] = {}
        # Phase 3(b) — companion snapshot of the previous prefix as a
        # plain string per (session, role). When drift is detected, the
        # next call's prefix is diffed against this snapshot so the
        # observability event can carry "first changed line index" +
        # excerpt. Keeps a single string per key (~tens of KB max) so
        # the dict bounds match _prefix_hashes.
        self._prefix_snapshots: dict[tuple[str, str], str] = {}
        # Canonical session-wide token tracker. Every successful
        # ``dispatch`` call mutates this in place via ``aggregate_tokens``,
        # so it is structurally impossible to bypass: any caller that
        # reaches a provider goes through dispatch. The legacy
        # ``state["token_tracker"]`` mirror is left in place for
        # backward-compatibility, but this dict is the source of truth
        # for end-of-run / status / checkpoint displays.
        self.session_tracker: dict[str, Any] = {}

    def session_cost_summary(self) -> dict[str, Any]:
        """Defensive copy of the canonical session tracker.

        Use this — not ``state["token_tracker"]`` — when reporting cost
        to the operator. Returns a shallow-copied dict with deep-copied
        per_model / per_stage sub-dicts so callers can mutate freely
        without disturbing the live tracker.
        """
        import copy as _copy
        snapshot = dict(self.session_tracker)
        for key in ("per_model", "per_stage"):
            if key in snapshot:
                snapshot[key] = _copy.deepcopy(snapshot[key])
        return snapshot

    async def _get_provider(self, model_key: str) -> BaseLLM:
        """Get or create a cached provider instance."""
        if model_key not in self._providers:
            provider = create_provider(
                model_key, ssl_verify=self.config.ssl_verify
            )
            # Stamp the cache flag on the provider so it knows whether to
            # emit ``cache_control`` markers (Anthropic) or stay on the
            # legacy string-form system payload. Set as an attribute
            # (rather than threading through chat_completion kwargs) to
            # keep the provider signatures stable for the existing test
            # doubles (`_StubProvider` etc).
            provider.prompt_cache_enabled = bool(self.config.prompt_cache_enabled)  # type: ignore[attr-defined]
            self._providers[model_key] = provider
        return self._providers[model_key]

    def _provider_from_model_key(self, model_key: str) -> str:
        """Return the provider name for ``model_key`` (e.g. ``"deepseek"``,
        ``"google"``, ``"ollama"``). Falls back to the leading colon-
        segment of the key when the model isn't in the registry — enough
        for the circuit breaker's bucket key without depending on the
        registry always being populated."""
        spec = _MODEL_REGISTRY.get(model_key)
        if spec is not None and spec.provider:
            return str(spec.provider)
        if ":" in model_key:
            return model_key.split(":", 1)[0]
        return model_key or "unknown"

    def _circuit_is_open(self, provider: str) -> bool:
        """Return True when recent 429/503 failures against ``provider``
        should force a fall-back to local Ollama for the next call
        targeting that same provider. Other providers' circuits stay
        closed regardless. The breaker auto-closes after
        ``_circuit_window_seconds`` of cool-down."""
        import time as _t
        now = _t.monotonic()
        open_until = self._circuit_open_until.get(provider, 0.0)
        if open_until and now < open_until:
            return True
        # Trim failures outside the rolling window (per-provider).
        failures = self._rate_limit_failures.get(provider)
        if failures is None:
            return False
        window_start = now - self._circuit_window_seconds
        while failures and failures[0] < window_start:
            failures.popleft()
        if len(failures) >= self._circuit_failure_threshold:
            # Open THIS provider's circuit for the rest of the window
            # plus a short buffer. Other providers unaffected.
            self._circuit_open_until[provider] = (
                now + max(60.0, self._circuit_window_seconds / 2)
            )
            logger.warning(
                "[gateway] Rate-limit circuit breaker OPEN for provider "
                "'%s': %d failures in last %ds. Forcing local fallback "
                "for %s-targeted roles until %.0fs from now. Other "
                "providers unaffected.",
                provider, len(failures),
                int(self._circuit_window_seconds),
                provider,
                self._circuit_open_until[provider] - now,
            )
            return True
        return False

    def _record_rate_limit_failure(self, provider: str) -> None:
        """Record a 429/503 failure against ``provider`` so THAT
        provider's circuit breaker can detect a burst without tripping
        every other provider along with it."""
        import time as _t
        self._rate_limit_failures[provider].append(_t.monotonic())

    async def _next_dump_seqno(self, session_id: str) -> int:
        """Allocate the next monotonic seqno for ``session_id`` dumps."""
        async with self._dump_seqno_lock:
            counter = self._dump_seqnos.get(session_id)
            if counter is None:
                counter = self._count_factory(1)
                self._dump_seqnos[session_id] = counter
            return next(counter)

    async def _dump_llm_call_to_disk(
        self,
        *,
        messages: list[dict[str, Any]],
        response: "LLMResponse",
        role: "NodeRole",
        cost_usd: float,
        elapsed_ms: int,
        note: str = "",
    ) -> None:
        """Persist a single LLM dispatch (input messages + response) to
        ``~/.harness/debug/<sid>_<seqno>_<role>_<model>[__<tag>].txt``.

        Gated by ``config.dump_llm_calls``. Best-effort: any I/O failure logs
        at debug and returns silently so dispatch is never blocked by dump
        problems. The file format mirrors the legacy
        ``_dump_repair_prompt_to_disk`` layout so existing tooling that reads
        ``repair_<sid>_<iter>.txt`` works on the unified files too.

        ``note`` marks a non-final capture — most importantly the EMPTY /
        pre-fallback responses that would otherwise be discarded before the
        end-of-dispatch dump ever runs. It is written into the header and
        slugified into a filename tag so ``ls`` surfaces the empties directly
        (e.g. ``..._deepseek-v4-pro__empty-retry-2.txt``). Diagnosing why a
        provider returns nothing is impossible without the exact
        ``reasoning_content`` / ``finish_reason`` / tool-call state captured
        here — an LLM emitting no content AND no tool call is the symptom this
        section makes legible.
        """
        if not bool(getattr(self.config, "dump_llm_calls", False)):
            return

        try:
            from harness.observability import get_active_session_id
            sid = get_active_session_id() or "unknown"
        except Exception:  # noqa: BLE001 — observability is best-effort here
            sid = "unknown"

        seqno = await self._next_dump_seqno(sid)
        sid_short = (sid.split("-")[0] if "-" in sid else sid) or "unknown"
        role_str = role.value if hasattr(role, "value") else str(role)
        model_short = (
            response.model.replace("/", "-").replace(":", "-")
            if isinstance(getattr(response, "model", None), str)
            else "unknown"
        )
        tag = re.sub(r"[^a-z0-9]+", "-", note.lower()).strip("-") if note else ""

        debug_dir = os.path.expanduser("~/.harness/debug")
        os.makedirs(debug_dir, exist_ok=True)
        fname = f"{sid_short}_{seqno:04d}_{role_str}_{model_short}"
        if tag:
            fname += f"__{tag}"
        path = os.path.join(debug_dir, f"{fname}.txt")

        usage = response.usage
        tool_calls = getattr(response, "tool_calls", None) or []
        header = (
            f"# LLM call {seqno}\n"
            f"# session: {sid}\n"
            + (f"# NOTE: {note}\n" if note else "")
            + f"# role: {role_str}  model: {response.model}  "
            f"finish: {response.finish_reason}\n"
            # prompt = the whole prompt; billed_in = the full-rate slice
            # (prompt minus cache hits). Before 2026-11-05 this line printed
            # the total under the name tokens_in, which made every analysis
            # of these dumps read the billed slice as the whole prompt.
            f"# prompt={usage.prompt_tokens}  "
            f"billed_in={usage.input_tokens}  "
            f"cached={usage.cached_tokens}  "
            f"tokens_out={usage.output_tokens}  "
            f"cost=${cost_usd:.6f}"
            + ("~est" if usage.cost_is_estimated else "")
            + f"  elapsed_ms={elapsed_ms}\n"
            f"# tool_calls={len(tool_calls)}  "
            f"content_chars={len(response.content) if isinstance(response.content, str) else 0}\n"
        )
        sections = [header]
        for i, msg in enumerate(messages):
            content = msg.get("content", "")
            if not isinstance(content, str):
                content = str(content)
            sections.append(
                f"\n---\n## input message {i}: role={msg.get('role', '?')}  "
                f"({len(content)} chars)\n---\n{content}\n"
            )
        response_text = response.content if isinstance(response.content, str) else str(response.content)
        sections.append(
            f"\n---\n## response  ({len(response_text)} chars)\n---\n{response_text}\n"
        )
        # Reasoning-model chain-of-thought — invisible in `content` but
        # billed in `usage.output_tokens`. Without this section a 3000-token
        # response that looks like a 50-char stub on the wire is impossible
        # to debug. Always emit the section header so the dump shape is
        # stable; the body is empty for non-reasoning models.
        reasoning_text = getattr(response, "reasoning_content", "") or ""
        sections.append(
            f"\n---\n## reasoning_content  ({len(reasoning_text)} chars)\n---\n{reasoning_text}\n"
        )
        # tool_calls — a tool-only turn is legitimately content-empty, so this
        # distinguishes "emitted a tool call" from a true null (no content AND
        # no tool call), which is the failure the empty-response capture exists
        # to explain.
        try:
            tc_repr = json.dumps(
                [{"name": (c or {}).get("name"), "input": (c or {}).get("input")}
                 for c in tool_calls],
                indent=2, default=str,
            )
        except Exception:  # noqa: BLE001 — dump formatting must never raise
            tc_repr = str(tool_calls)
        sections.append(
            f"\n---\n## tool_calls  ({len(tool_calls)})\n---\n{tc_repr}\n"
        )

        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(sections))

        logger.debug("[gateway] LLM call dumped: %s", path)

        # Retention: keep the dump dir under config.dump_max_files by
        # deleting the oldest files (mtime). Best-effort.
        cap = int(getattr(self.config, "dump_max_files", 0) or 0)
        if cap > 0:
            try:
                _prune_debug_dumps(debug_dir, cap)
            except Exception as exc:  # noqa: BLE001 — never block dispatch
                logger.debug("[gateway] dump retention skipped: %s", exc)

    async def close(self) -> None:
        """Close all open provider HTTP clients."""
        for provider in self._providers.values():
            await provider.close()
        self._providers.clear()

    def _normalized_ollama_local_key(self) -> str:
        """Return the ``ollama:<model>`` key for the configured local
        fallback, tolerating an already-prefixed config value.

        Operators sometimes write ``ollama_local_model:
        "ollama:qwen2.5-coder:14b"`` (matching the shape of every other
        model_routing.* value) instead of the bare ``"qwen2.5-coder:14b"``.
        Naively prepending ``ollama:`` produced ``ollama:ollama:...``,
        which the provider registry rejects as unregistered and crashes
        the graph inside ``_get_provider`` (session 44c5e194 hit this on
        the budget-low fallback path). Strip any leading ``ollama:`` and
        prepend a single, canonical one so both config shapes work.
        """
        raw = (self.config.ollama_local_model or "").strip()
        if raw.startswith("ollama:"):
            raw = raw[len("ollama:"):].lstrip()
        return f"ollama:{raw}"

    def select_model(self, role: NodeRole, force_local: bool = False) -> str:
        """
        Select the appropriate model for a given node role based on config.

        Args:
            role: The graph node making the request.
            force_local: If True (or config.force_local_only), use local Ollama only.

        Returns:
            The canonical model key to use.
        """
        if force_local or self.config.force_local_only:
            return self._normalized_ollama_local_key()

        if role == NodeRole.PLANNING:
            return self.config.planning_primary
        elif role == NodeRole.PATCHING:
            return self.config.patching_primary
        elif role == NodeRole.REPAIR:
            return self.config.repair_primary
        elif role == NodeRole.JUDGMENT:
            # Auxiliary judgment calls (HITL summary, patcher-rejection
            # diagnosis, autofix classification) reuse the cheap repair
            # model — they're one-shot adviser calls, not part of the
            # repair loop itself. Distinct role keeps the gateway's
            # cache-drift bucket separate.
            return self.config.repair_primary
        elif role == NodeRole.DOC_REVIEWER:
            # No silent fallback: empty means reviewer is not configured. The
            # caller (spec_review_node) must check this and skip the call.
            return self.config.doc_reviewer_primary
        elif role == NodeRole.CODE_REVIEWER:
            return self.config.code_reviewer_primary
        elif role == NodeRole.DECOMPOSITION:
            # Defaulted to planning_primary at config load when unset, so this
            # always resolves to a configured model.
            return self.config.decomposition_primary or self.config.planning_primary
        elif role == NodeRole.DECOMPOSITION_REVIEWER:
            # Empty == review not configured; the gap-fill node checks this and
            # skips the review pass (like doc/code reviewer).
            return self.config.decomposition_reviewer_primary
        else:
            return self.config.patching_primary  # Default

    def should_use_thinking(self, role: NodeRole) -> bool:
        """Determine if thinking/reasoning mode should be enabled for this role."""
        if role == NodeRole.PLANNING:
            return self.config.planning_mode.lower() == "thinking" or self.config.planning_mode.lower() == "thinking_max"
        elif role == NodeRole.PATCHING:
            return self.config.patching_mode.lower() == "thinking" or self.config.patching_mode.lower() == "thinking_max"
        elif role == NodeRole.REPAIR:
            return self.config.repair_mode.lower() == "thinking" or self.config.repair_mode.lower() == "thinking_max"
        elif role == NodeRole.JUDGMENT:
            # Adviser calls are cheap and short; thinking mode would
            # multiply their cost without changing the answer. Always off.
            return False
        elif role == NodeRole.DOC_REVIEWER:
            return self.config.doc_reviewer_mode.lower() in ("thinking", "thinking_max")
        elif role == NodeRole.CODE_REVIEWER:
            return self.config.code_reviewer_mode.lower() in ("thinking", "thinking_max")
        elif role == NodeRole.DECOMPOSITION:
            mode = (self.config.decomposition_mode or self.config.planning_mode).lower()
            return mode in ("thinking", "thinking_max")
        elif role == NodeRole.DECOMPOSITION_REVIEWER:
            return self.config.decomposition_reviewer_mode.lower() in ("thinking", "thinking_max")
        return False

    def _role_fallback(self, role: NodeRole) -> tuple[str, Optional[bool]]:
        """The configured fallback model key + its thinking mode for ``role``,
        or ``("", None)`` when no fallback is set.

        Consumed by :meth:`dispatch` when the primary returns nothing usable,
        so ``<role>_fallback`` actually covers a primary that isn't working
        (lumina 019fff37: deepseek-v4-pro returned empty patching responses;
        the moonshot:kimi-k3 fallback was configured but never fired). Judgment
        reuses the repair fallback, mirroring :meth:`select_model`."""
        def _thinks(mode: str) -> bool:
            return (mode or "").lower() in ("thinking", "thinking_max")
        c = self.config
        if role == NodeRole.PATCHING:
            return c.patching_fallback, _thinks(c.patching_fallback_mode)
        if role in (NodeRole.REPAIR, NodeRole.JUDGMENT):
            return c.repair_fallback, _thinks(c.repair_fallback_mode)
        if role == NodeRole.PLANNING:
            return c.planning_fallback, _thinks(c.planning_fallback_mode)
        if role == NodeRole.DOC_REVIEWER:
            return c.doc_reviewer_fallback, _thinks(c.doc_reviewer_fallback_mode)
        if role == NodeRole.CODE_REVIEWER:
            return c.code_reviewer_fallback, _thinks(c.code_reviewer_fallback_mode)
        if role == NodeRole.DECOMPOSITION:
            return (c.decomposition_fallback,
                    _thinks(c.decomposition_fallback_mode))
        if role == NodeRole.DECOMPOSITION_REVIEWER:
            return (c.decomposition_reviewer_fallback,
                    _thinks(c.decomposition_reviewer_fallback_mode))
        return "", None

    async def _fallback_dispatch(
        self, *, reason: str, role: NodeRole, model_key: str,
        model_override: Optional[str], force_local: bool,
        messages: list[dict[str, Any]], budget_remaining_usd: float,
        accumulated_cost: float, tools: Any, cache_family: Any,
        llm_kwargs: dict[str, Any], stable_messages: int = 2,
    ) -> LLMResponse:
        """Fail over to the ``<role>_fallback`` model for THIS call only.

        ``model_override`` is not sticky across dispatch calls, so the next
        round automatically returns to the primary (the user's "come back to
        the original patching LLM after one round" contract). When no fallback
        is configured — or when we are ALREADY in a fallback attempt
        (``model_override`` set) and it too failed — raise
        :class:`EmptyLLMResponseError`, which routes to HITL: primary and
        fallback both unavailable needs another model or external handling.
        """
        _fb_model, _fb_thinking = self._role_fallback(role)
        if (model_override is None and not force_local
                and _fb_model and _fb_model != model_key):
            logger.warning(
                "[gateway] %s (role=%s, model=%s); falling back to %s "
                "for this call (reverts to primary next round).",
                reason, role.value, model_key, _fb_model,
            )
            return await self.dispatch(
                messages=messages,
                role=role,
                budget_remaining_usd=max(0.0, budget_remaining_usd - accumulated_cost),
                force_local=force_local,
                model_override=_fb_model,
                tools=tools,
                cache_family=cache_family,
                stable_messages=stable_messages,
                _thinking_override=_fb_thinking,
                **llm_kwargs,
            )
        raise EmptyLLMResponseError(
            f"{reason} (role={role.value}, model={model_key}). "
            + ("Fallback model was also non-responsive"
               if model_override is not None else "No fallback model configured")
            + " — primary and fallback both unavailable; needs another model "
            "or external handling."
        )

    async def _infra_recover(
        self, *, kind: str, detail: str, provider: Any, role: NodeRole,
        cause: BaseException, redispatch: Any,
    ) -> Any:
        """Wait in place for the infrastructure, then re-send; else suspend.

        ``redispatch`` re-issues the SAME call. The count of consecutive
        recoveries is reset by the first dispatch that succeeds, so an outage
        that keeps returning ends in :class:`InfrastructureUnavailable` instead
        of an endless wait-retry loop.
        """
        cfg = _infra.get_config()
        node = f"llm:{role.value if hasattr(role, 'value') else role}"
        if not cfg.enabled:
            raise cause
        host = _infra.provider_host(provider.spec.provider, provider.spec.api_base_url)
        required = [host] if host else None
        if self._infra_recoveries >= cfg.max_in_place_recoveries:
            _, probes = await _infra.probe_kind(kind, required_hosts=required)
            raise _infra.InfrastructureUnavailable(
                kind, detail, node=node, probes=[p.as_dict() for p in probes],
            ) from cause
        healthy, probes = await _infra.wait_until_healthy(
            kind, detail, node=node, required_hosts=required,
        )
        if not healthy:
            raise _infra.InfrastructureUnavailable(
                kind, detail, node=node, probes=[p.as_dict() for p in probes],
            ) from cause
        self._infra_recoveries += 1
        logger.warning(
            "[gateway] Infrastructure recovered (%s); re-sending the call "
            "(recovery %d/%d).", kind, self._infra_recoveries,
            cfg.max_in_place_recoveries,
        )
        return await redispatch()

    def _request_timeout_for(self, role: NodeRole) -> "httpx.Timeout":
        """Resolve the per-call HTTP timeout for ``role`` as an ``httpx.Timeout``.

        Read = ``llm_dispatch.request_timeout_per_role.<role>`` when set, else
        ``llm_dispatch.request_timeout_seconds``; connect =
        ``llm_dispatch.connect_timeout_seconds``. Generous by design — a slow
        reasoning model that takes a minute+ is a working call, not a failure,
        so we never treat a long-but-progressing dispatch as a timeout.

        NOT a deadline, despite what this docstring used to claim by saying
        "read/overall". httpx applies it BETWEEN consecutive bytes, so a
        trickle of keep-alive bytes resets it indefinitely. The end-to-end
        ceiling is :meth:`_total_timeout_for`, enforced in ``_call``.
        """
        per_role = self.config.request_timeout_per_role or {}
        role_key = role.value if hasattr(role, "value") else str(role)
        read = float(per_role.get(role_key, self.config.request_timeout_seconds))
        return httpx.Timeout(read, connect=float(self.config.connect_timeout_seconds))

    def _total_timeout_for(self, role: NodeRole) -> float:
        """Wall-clock ceiling in seconds for ONE dispatch attempt by ``role``.

        ``llm_dispatch.total_request_timeout_per_role.<role>`` when set, else
        ``llm_dispatch.total_request_timeout_seconds``. See
        DEFAULT_TOTAL_REQUEST_TIMEOUT_SECONDS for why this exists separately
        from the httpx read timeout.
        """
        per_role = self.config.total_request_timeout_per_role or {}
        role_key = role.value if hasattr(role, "value") else str(role)
        return float(
            per_role.get(role_key, self.config.total_request_timeout_seconds)
        )

    def _stall_watchdog_seconds_for(self, role: NodeRole) -> float:
        """How long a dispatch by ``role`` may run before the stall watchdog
        dumps stacks: ``llm_dispatch.stall_watchdog_seconds_per_role.<role>``
        when set, else ``llm_dispatch.stall_watchdog_seconds``. 0 is off."""
        per_role = getattr(self.config, "stall_watchdog_seconds_per_role", None) or {}
        role_key = role.value if hasattr(role, "value") else str(role)
        if role_key in per_role:
            return float(per_role[role_key])
        return float(getattr(self.config, "stall_watchdog_seconds", 0.0) or 0.0)

    def _max_tokens_for(self, role: NodeRole) -> Optional[int]:
        """Resolve the per-call max_tokens ceiling for ``role``.

        Looks up ``llm_dispatch.max_tokens_per_role.<role>`` from config;
        falls back to ``llm_dispatch.max_tokens_default``. Returning
        ``None`` means "no limit" — the dispatch path omits the
        ``max_tokens`` kwarg and the provider's own per-request cap
        applies.

        A per-role entry whose key is present but value is blank
        (``None``) overrides the default with "no limit" rather than
        inheriting it. A missing key falls through to the default. Roles
        absent from the map (e.g. a future NodeRole addition shipped
        before the operator updates config) inherit the default — they
        don't crash. validate_config_strict already clamped provided
        ints into [256, 32768], so non-None results are always usable.
        """
        per_role = self.config.max_tokens_per_role or {}
        if role.value in per_role:
            value = per_role[role.value]
            return value if isinstance(value, int) and value > 0 else None
        return self.config.max_tokens_default

    def _get_models_with_keys(self) -> list[tuple[str, ModelSpec]]:
        """Return all registered non-Ollama models that have a resolvable API key."""
        keyed: list[tuple[str, ModelSpec]] = []
        for model_key, spec in _MODEL_REGISTRY.items():
            if spec.provider == "ollama":
                continue
            # Check resolution order: env var → config api_key
            key = os.environ.get(f"{spec.provider.upper()}_API_KEY", "") or spec.api_key
            if key:
                keyed.append((model_key, spec))
        return keyed

    def _get_ollama_models(self) -> list[str]:
        """Return all registered Ollama model keys."""
        return [key for key, spec in _MODEL_REGISTRY.items() if spec.provider == "ollama"]

    # ------------------------------------------------------------------
    # Spend we are billed for but never get to read
    # ------------------------------------------------------------------

    @staticmethod
    def _provider_billed_despite_failure(
        exc: BaseException, *, charge_read_timeouts: bool, charge_server_errors: bool,
    ) -> str:
        """Name the billing class of a failed attempt, or "" if unbilled.

        The distinction is about how far the request got, not how it looked
        to us:

        - ``httpx.ReadTimeout`` — the request was delivered and the server
          was generating when we stopped waiting. Generation does not stop
          because the client hung up, so these tokens ARE billed. Our own
          total-dispatch-deadline abort is deliberately raised as a
          ReadTimeout, so it lands here too, which is correct: the only
          difference from a real read timeout is which clock gave up.
        - ``ConnectTimeout`` / ``ConnectError`` / ``WriteTimeout`` /
          ``PoolTimeout`` — the prompt never fully reached the provider, so
          there is nothing to bill. Note ConnectTimeout is a sibling of
          ReadTimeout under TimeoutException, not a subclass, so the
          isinstance check below separates them correctly.
        - 429 — rejected before any generation. Not billed.
        - 4xx — rejected (bad key, no credit, bad schema). Not billed.
        - 5xx — ambiguous. Usually a gateway refusing the request before it
          reached a GPU, occasionally a failure after generation. Defaults
          to NOT charged, because guessing high on the common case would
          inflate every total; operators who see otherwise on their own
          provider can turn it on.
        """
        if charge_read_timeouts and isinstance(exc, httpx.ReadTimeout):
            return "read_timeout"
        if charge_server_errors and isinstance(exc, httpx.HTTPStatusError):
            try:
                if int(exc.response.status_code) >= 500:
                    return "server_error"
            except Exception:  # noqa: BLE001 — a malformed response is not billable
                return ""
        return ""

    def _charge_unread_attempt(
        self,
        *,
        exc: BaseException,
        role: NodeRole,
        model_key: str,
        spec: ModelSpec,
        est_prompt_tokens: int,
        sent_at: Optional[_dt.datetime] = None,
    ) -> float:
        """Book an estimated charge for an attempt whose response we lost.

        Both unknowns are estimated from THIS session's own measurements for
        THIS role rather than from a constant, so the estimate tracks the
        workload instead of a guess made when the code was written:

        - how much of the prompt was a cache hit — taken from the hit ratio
          the role has actually been getting. With no observation yet the
          ratio is 0, which is not a pessimistic fudge but the truth: the
          first call of a session has nothing to hit.
        - how many output tokens came back — the role's mean so far, falling
          back to ``token_budget.retry_charge.fallback_output_tokens`` on a
          cold start.

        The result is marked ``cost_is_estimated`` so no downstream total
        can mistake it for something a provider told us, and it is added to
        ``_unread_attempt_debt_usd`` so the next dispatch deducts it from
        the caller's budget. Returns the amount charged (0.0 when disabled
        or when the failure class is not billed).
        """
        cfg = getattr(self.config, "retry_charge", None) or {}
        if not bool(cfg.get("enabled", True)):
            return 0.0
        kind = self._provider_billed_despite_failure(
            exc,
            charge_read_timeouts=bool(cfg.get("charge_read_timeouts", True)),
            charge_server_errors=bool(cfg.get("charge_server_errors", False)),
        )
        if not kind:
            return 0.0

        role_key = role.value if hasattr(role, "value") else str(role)
        stage = (self.session_tracker.get("per_stage") or {}).get(role_key) or {}
        seen_cached = int(stage.get("cached_tokens", 0) or 0)
        seen_input = int(stage.get("input_tokens", 0) or 0)
        hit_ratio = (
            seen_cached / (seen_cached + seen_input)
            if (seen_cached + seen_input) > 0
            else 0.0
        )
        calls = int(stage.get("calls", 0) or 0)
        est_output = (
            int(round(int(stage.get("output_tokens", 0) or 0) / calls))
            if calls > 0
            else int(cfg.get("fallback_output_tokens", 2000) or 0)
        )

        prompt = max(0, int(est_prompt_tokens))
        cached = int(round(prompt * hit_ratio))
        usage = TokenUsage(
            input_tokens=max(0, prompt - cached),
            output_tokens=max(0, est_output),
            cached_tokens=cached,
            model_name=spec.model_id,
            cost_is_estimated=True,
        )
        usage.cost_usd = self.compute_cost_for(spec, usage, at=sent_at)
        if usage.cost_usd <= 0.0:
            return 0.0

        self._unread_attempt_debt_usd += usage.cost_usd
        self.aggregate_tokens(self.session_tracker, usage, role=role)
        logger.warning(
            "[gateway] Attempt lost to %s on %s (role=%s) but the provider "
            "billed it. Charging an estimated $%.6f "
            "(prompt~%d, cache_hit_ratio=%.2f, output~%d). Carried as debt "
            "against the next dispatch's budget.",
            kind, model_key, role_key, usage.cost_usd, prompt, hit_ratio,
            usage.output_tokens,
        )
        try:
            from harness.observability import emit_event
            emit_event(
                "llm_call_unread_attempt",
                model=spec.model_id,
                role=role_key,
                failure_kind=kind,
                tokens_in=usage.input_tokens,
                cached_tokens=usage.cached_tokens,
                tokens_out=usage.output_tokens,
                cost_usd=usage.cost_usd,
                estimated=True,
            )
        except Exception:  # noqa: BLE001 — observability must never break dispatch
            pass
        return usage.cost_usd

    @staticmethod
    def compute_cost_for(
        spec: ModelSpec, usage: TokenUsage, *, at: Optional[_dt.datetime] = None
    ) -> float:
        """Price a usage record against a spec without a provider instance.

        The estimated-charge path has a spec but no live provider (the call
        it is pricing never completed), and the rate resolution must be the
        same one the real billing path uses or the two will drift.
        """
        return spec.rates_at(at).price(usage)

    async def _bounded_attempt(
        self,
        provider: BaseLLM,
        kw: dict[str, Any],
        *,
        deadline: float,
        role: NodeRole,
        model_key: str,
    ) -> LLMResponse:
        """One provider call under a TOTAL wall-clock deadline.

        Converts the expiry into ``httpx.ReadTimeout`` so every existing
        timeout path -- retry_with_backoff, the network cool-off,
        fallback_on_timeout -- handles it unchanged. A stalled read is
        exactly what this is, just detected by us instead of by a
        between-bytes clock that never fires.

        A method rather than a closure so the attempt boundary has a name:
        the unread-attempt charge wraps calls to THIS, and a nested
        function that each retry redefined made it impossible to say where
        one billed attempt ended and the next began.
        """
        try:
            async with asyncio.timeout(deadline):
                try:
                    return await _infra.run_until_wake(provider.chat_completion(**kw))
                except _infra.HostWoke as woke:
                    # The host slept under an open request: its socket is dead
                    # and would sit until the (long) read timeout. Surface it as
                    # a connection failure so the existing retry / cool-off /
                    # wait-in-place path re-sends it on a fresh connection.
                    # Not charged: a ConnectError is never a billed attempt.
                    raise httpx.ConnectError(str(woke)) from woke
        except TimeoutError as exc:
            logger.warning(
                "[gateway] dispatch exceeded its total deadline of "
                "%.0fs (role=%s, model=%s) — aborting the attempt. "
                "The HTTP read was still open: httpx bounds the gap "
                "between bytes, not the call.",
                deadline,
                role.value if hasattr(role, "value") else role,
                model_key,
            )
            raise httpx.ReadTimeout(
                f"total dispatch deadline of {deadline:.0f}s exceeded"
            ) from exc

    def _drain_unread_attempt_debt(self) -> float:
        """Take the accumulated unread-attempt charge and reset it."""
        debt = self._unread_attempt_debt_usd
        self._unread_attempt_debt_usd = 0.0
        return debt

    async def dispatch(
        self,
        *,
        messages: list[dict[str, Any]],
        role: NodeRole,
        **kwargs: Any,
    ) -> tuple[LLMResponse, float]:
        """Dispatch under the stall watchdog; see :meth:`_dispatch_guarded`.

        A separate wrapper rather than a ``try``/``finally`` inside the body
        below because the whole dispatch has to be covered, post-response work
        included. Run 01a1790b stopped dead with the provider call already
        returned, and a watch that ended where ``chat_completion`` ends would
        have had nothing to say about it.

        The watchdog never raises, cancels or retries. It writes stacks.
        """
        from harness.stall_watchdog import watch

        role_str = role.value if hasattr(role, "value") else str(role)
        with watch(
            f"dispatch-{role_str}",
            soft_seconds=self._stall_watchdog_seconds_for(role),
            repeat_seconds=float(
                getattr(self.config, "stall_watchdog_repeat_seconds", 0.0) or 0.0
            ),
            hard_seconds=float(
                getattr(self.config, "stall_watchdog_hard_seconds", 0.0) or 0.0
            ),
        ):
            result = await self._dispatch_guarded(
                messages=messages, role=role, **kwargs,
            )
            self._infra_recoveries = 0
            return result

    async def _dispatch_guarded(
        self,
        *,
        messages: list[dict[str, Any]],
        role: NodeRole,
        budget_remaining_usd: float,
        force_local: bool = False,
        model_override: Optional[str] = None,
        tools: Optional[list[dict[str, Any]]] = None,
        tool_choice: Optional[str] = None,
        cache_family: Optional[str] = None,
        stable_messages: int = 2,
        _thinking_override: Optional[bool] = None,
        **llm_kwargs: Any,
    ) -> tuple[LLMResponse, float]:
        """
        Dispatch an LLM call with full guardrails.

        Args:
            messages: The conversation messages array.
            role: Which graph node is making the call.
            budget_remaining_usd: Current remaining budget. If <= 0, the call is refused.
            force_local: If True, force local Ollama inference.
            model_override: Optional model key to use for this call only,
                bypassing `select_model(role)`. Use this for one-shot
                escalation (e.g., repair attempt 3 → reasoning model) instead
                of mutating gateway.config, which would race in concurrent
                dispatches and leak state on exception.
            cache_family: Fine-grained bucket for prefix-drift accounting.
                Defaults to ``role.value``. Callsites that legitimately
                share a role but NOT a system prompt (e.g. the ~5+ distinct
                planning entrypoints — requirements synth, architecture
                synth, story decomposition, batch planning, spec review)
                should each pass a distinct string like
                ``"planning:requirements_synthesis"``. The drift detector
                keys on ``(session_id, cache_family)`` instead of
                ``(session_id, role.value)``, so between-family drift stops
                producing false-positive warnings and remaining drift within
                a family is load-bearing signal (a real cache leak).
            stable_messages: How many leading messages are meant to be the
                same on every call of ``cache_family``; the drift check
                compares only those. The default 2 is a system message plus
                a fixed preamble. A family whose system message holds all of
                its shared text and whose one user message is the call's own
                question (the specification check) passes 1, or every call
                would be reported as drift.
            **llm_kwargs: Additional parameters passed to the provider's chat_completion.

        Returns:
            A tuple of (LLMResponse, new_budget_remaining_usd).

        Raises:
            RuntimeError: If the budget is exhausted.
        """
        # A history whose tool calls and results do not pair up is rejected by
        # every provider; heal it at the one boundary all dispatches cross.
        messages = _heal_tool_pairing(messages)

        # Financial guardrail
        if budget_remaining_usd <= 0.0:
            try:
                from harness.observability import log_failure
                log_failure(
                    "token_budget_exhausted",
                    hard_cap_usd=self.config.hard_cap_usd,
                    budget_remaining_usd=budget_remaining_usd,
                    role=role.name if hasattr(role, "name") else str(role),
                )
            except Exception:  # noqa: BLE001 — telemetry must not mask the guardrail
                pass
            raise RuntimeError(
                f"[GUARDRAIL EXHAUSTED]: Active session hit the ${self.config.hard_cap_usd:.2f} threshold. "
                f"Budget remaining: ${budget_remaining_usd:.4f}"
            )

        # Settle any spend billed to us since the last dispatch that no usage
        # block described (lost attempts -- see _charge_unread_attempt). It is
        # applied HERE, before the pre-flight estimate, so the debt narrows the
        # budget this call is checked against and is reflected in the budget
        # this call returns. Deliberately after the exhaustion guard above: if
        # we are already at zero we return without draining, and the debt
        # stays pending rather than evaporating.
        _unread_debt = self._drain_unread_attempt_debt()
        if _unread_debt > 0.0:
            budget_remaining_usd = max(0.0, budget_remaining_usd - _unread_debt)
            logger.warning(
                "[gateway] Applying $%.6f of previously unbilled attempt "
                "spend to the budget. Remaining: $%.4f",
                _unread_debt, budget_remaining_usd,
            )

        # P1.9: 429/503 circuit breaker — if recent rate-limit bursts have
        # piled up FOR THE SPECIFIC PROVIDER this role would target,
        # divert this call to local Ollama. Other providers' calls are
        # untouched (2026-07-10 fix: session 44c5e194's Google rate-
        # limit was blowing up Deepseek-role dispatches too).
        #
        # We must resolve the tentative model_key BEFORE the circuit
        # check so we know which provider's bucket to consult. If the
        # circuit is open for that provider, we then flip force_local
        # and re-select (which returns the Ollama key).
        if model_override and not force_local:
            _tentative_model_key = model_override
        else:
            _tentative_model_key = self.select_model(role, force_local=force_local)
        _tentative_provider = self._provider_from_model_key(_tentative_model_key)
        if (
            not force_local
            and not self.config.force_local_only
            and _tentative_provider != "ollama"
            and self._circuit_is_open(_tentative_provider)
        ):
            logger.warning(
                "[gateway] Rate-limit circuit OPEN for provider '%s' — "
                "diverting role=%s to local Ollama. Other providers "
                "still healthy.",
                _tentative_provider, role.value,
            )
            force_local = True

        # Select model + provider — explicit override wins over role-based routing.
        if model_override and not force_local:
            model_key = model_override
        else:
            model_key = self.select_model(role, force_local=force_local)
        _fb_key, _fb_thinks = self._role_fallback(role)
        if _thinking_override is not None:
            thinking = _thinking_override
        elif model_override and not force_local and model_override == _fb_key:
            # Asking for the role's fallback model means asking for it the way
            # it is configured, thinking mode included.
            thinking = bool(_fb_thinks)
        else:
            thinking = self.should_use_thinking(role)

        # If budget is low and not forcing local, fall back to ollama to preserve budget
        if budget_remaining_usd < self.config.force_local_below_usd and not force_local and not self.config.force_local_only:
            # Audit §4.8: skip the rewrite when ``ollama_local_model`` isn't
            # configured. Without the guard, ``model_key = "ollama:"``
            # crashed in ``_get_provider`` with a cryptic ValueError exactly
            # when the operator most needed graceful degradation. Let the
            # dispatch continue with the originally-selected model and
            # surface a clear BudgetTooLowError if it ultimately fails.
            if not (self.config.ollama_local_model or "").strip():
                logger.warning(
                    "[gateway] Budget low ($%.4f) but ollama_local_model "
                    "is unset — staying on %s rather than crashing.",
                    budget_remaining_usd, model_key,
                )
            else:
                logger.info(
                    "[gateway] Budget low ($%.4f). Switching to local Ollama to preserve remaining budget.",
                    budget_remaining_usd,
                )
                model_key = self._normalized_ollama_local_key()
                force_local = True
                thinking = False

        provider = await self._get_provider(model_key)

        # --- Smart API Key Resolution ---
        if provider.spec.provider != "ollama" and not provider.api_key:
            # The configured model has no key. Scan all registered models for keys.
            keyed_models = self._get_models_with_keys()
            ollama_models = self._get_ollama_models()

            if len(keyed_models) == 1:
                # Exactly one model has a key — auto-consolidate all roles to it
                auto_model, auto_spec = keyed_models[0]
                logger.warning(
                    "[gateway] Configured model '%s' has no API key. "
                    "Only one model with a key found ('%s'). Auto-consolidating all roles to it.",
                    model_key, auto_model,
                )
                model_key = auto_model
                provider = await self._get_provider(auto_model)
            elif len(keyed_models) > 1:
                # Multiple models have keys — tell user which one to configure
                keyed_names = [name for name, _ in keyed_models]
                raise RuntimeError(
                    f"[API KEY MISSING]: No API key configured for '{model_key}'.\n"
                    f"  However, {len(keyed_models)} other model(s) already have keys configured: {', '.join(keyed_names)}.\n"
                    f"  To use '{model_key}', add its API key to <teane_root>/config/config.json or set the "
                    f"{provider.spec.provider.upper()}_API_KEY environment variable.\n"
                    f"  To use a different model that already has a key, update 'model_routing' in your config to "
                    f"point to one of: {', '.join(keyed_names)}."
                )
            elif len(ollama_models) > 0:
                # No remote models have keys, but Ollama is available — suggest it
                raise RuntimeError(
                    f"[API KEY MISSING]: No API key configured for '{model_key}', and no other remote "
                    f"models have keys either.\n"
                    f"  However, local Ollama model(s) are registered: {', '.join(ollama_models)}.\n"
                    f"  To use local inference, set \"force_local_only\": true in your config's "
                    f"model_routing section, or add an API key as described below.\n"
                    f"\n"
                    f"  To add an API key, either:\n"
                    f"  1. Set the {provider.spec.provider.upper()}_API_KEY environment variable\n"
                    f"  2. Add \"api_key\" to the model entry in <teane_root>/config/config.json"
                )
            else:
                # No models have keys at all — standard error
                env_var = f"{provider.spec.provider.upper()}_API_KEY"
                raise RuntimeError(
                    f"[API KEY MISSING]: No API key configured for '{model_key}'. "
                    f"No other registered models have API keys either.\n"
                    f"\n"
                    f"  To fix this, you have two options:\n"
                    f"\n"
                    f"  1. Set the {env_var} environment variable:\n"
                    f"     export {env_var}=\"your-api-key-here\"\n"
                    f"\n"
                    f"  2. Add \"api_key\" to the model entry in <teane_root>/config/config.json:\n"
                    f"     {{\n"
                    f"       \"models\": {{\n"
                    f"         \"{model_key}\": {{\n"
                    f"           \"provider\": \"{provider.spec.provider}\",\n"
                    f"           \"model_id\": \"{provider.spec.model_id}\",\n"
                    f"           \"api_key\": \"your-api-key-here\",\n"
                    f"           ...\n"
                    f"         }}\n"
                    f"       }}\n"
                    f"     }}"
                )

        spec = provider.spec

        # --- B6 native tool-use gate ---
        # ``tools`` only flows through to the provider when (a) the gateway
        # is configured for structured tools and (b) the routed model
        # actually supports them. If either is false we drop the tool
        # array silently and let the caller's text-DSL parsing handle the
        # response. This keeps an operator who flips ``use_structured_tools``
        # but routes patching to an Ollama model without tool support from
        # hard-failing every patching turn.
        effective_tools: Optional[list[dict[str, Any]]] = None
        if tools and self.config.use_structured_tools and spec.supports_tools:
            effective_tools = list(tools)
        elif tools and not (self.config.use_structured_tools and spec.supports_tools):
            # WARNING, not debug: the system prompt now teaches exactly one
            # dialect (graph._build_patch_interface_block). It resolves tool
            # capability from config's ``models``/``model_routing``, which
            # covers a model the config declares tool-incapable — but not one
            # whose capability is only known here (bundled price defaults, a
            # late routing override). In that case the prompt says "call the
            # tools" while this suppresses them, leaving the model no way to
            # emit a change. Loud so the mismatch is diagnosable from the log
            # instead of looking like an unexplained empty response.
            logger.warning(
                "[gateway] tools= passed but SUPPRESSED (use_structured_tools=%s, "
                "model=%s supports_tools=%s). If the system prompt was built in "
                "native-tool mode, this model has neither tools nor a text DSL "
                "to use — set patcher.use_structured_tools=false, or declare "
                "supports_tools for %s in config models.",
                self.config.use_structured_tools, model_key, spec.supports_tools,
                model_key,
            )
        # tool_choice is meaningless — and a 400 on OpenAI-compat backends —
        # without the tools array it names, so it dies with the suppression
        # above rather than leaking onto a tool-less request.
        effective_tool_choice = tool_choice if effective_tools else None
        if tool_choice and not effective_tools:
            logger.debug(
                "[gateway] tool_choice=%r dropped with the suppressed tools "
                "array.", tool_choice,
            )

        # --- Redact secrets from messages before transmission ---
        # Fail-closed: if the redactor cannot be loaded (missing module,
        # syntax error in the file, broken install), refuse to send rather
        # than ship raw messages — silent skip would mean secrets in
        # outbound API calls. The redactor is a hard dependency of the
        # gateway's security contract.
        try:
            from harness.redactor import redact_messages
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(
                f"Refusing to dispatch: secret redactor unavailable ({e!r}). "
                f"Fix harness.redactor before retrying."
            ) from e
        messages = redact_messages(messages)

        # Anchor system prompt at messages[0] for prefix caching. Skip
        # the anchor check for JUDGMENT — those calls intentionally ship
        # one-shot user-only prompts (see ``_maybe_judgment_llm``); the
        # anchor warning would fire on every one of them without any
        # actionable signal (prefix caching wouldn't help a ~440-token
        # one-shot even if it did fire). CODE_REVIEWER is skipped for
        # the same reason drift tracking is skipped below: every review
        # dispatch feeds a different diff-under-review, so the warning
        # would fire on every call with no cache-recoverable prefix.
        if role not in (NodeRole.JUDGMENT, NodeRole.CODE_REVIEWER):
            messages = ensure_prefix_cache_anchor(list(messages))
        else:
            messages = list(messages)

        # Prefix-stability drift detection. The first 2 messages of every
        # request should be byte-stable across calls in the same role
        # (system prompt + immutable preamble). When the hash changes,
        # OpenAI/DeepSeek auto-caches miss silently — surface it as an
        # observability event so we can chase the leak.
        #
        # JUDGMENT calls (HITL summary, patcher-rejection diagnosis,
        # autofix classifier) intentionally ship one-shot user-only
        # prompts that vary by purpose, so prefix drift is the norm and
        # tracking it just produces noise warnings. Skip the whole
        # detector for that role.
        #
        # CODE_REVIEWER dispatches take a different diff-under-review on
        # every call by design — the reviewer's input IS the modified
        # files. Session 6177bcec cache_prefix_drift events for
        # code_reviewer showed the divergence sitting inside the file
        # snapshots (declarative_base vs DeclarativeBase, db.commit vs
        # db.flush, requirements.txt vs server/services/filing_index.py
        # — each one legitimate content churn). Same argument as
        # JUDGMENT: no bucket split fixes content-unique input, so track
        # drift on the reviewer role produces noise without signal.
        try:
            from harness.observability import get_active_session_id, emit_event
            _sid = get_active_session_id() or "unknown"
        except Exception:  # noqa: BLE001 — telemetry is best-effort
            _sid = "unknown"
            emit_event = None  # type: ignore[assignment]
        try:
            if role in (NodeRole.JUDGMENT, NodeRole.CODE_REVIEWER):
                raise _SkipDriftDetection
            _prefix_hash = hash_stable_prefix(
                messages, n_stable=stable_messages, tools=effective_tools,
            )
            # cache_family lets callsites that share a role but NOT a
            # system prompt (planning is the loudest offender — 5+ entry
            # points with distinct prompts) each occupy their own drift
            # bucket, so between-family drift stops looking like a cache
            # leak. Falls back to role.value so untouched callsites keep
            # their current behaviour.
            _drift_family = cache_family or role.value
            _drift_key = (_sid, _drift_family)
            _last_hash = self._prefix_hashes.get(_drift_key)
            if _last_hash is not None and _last_hash != _prefix_hash:
                _family_note = (
                    f" family={_drift_family}"
                    if cache_family is not None
                    else ""
                )
                logger.warning(
                    "[gateway] cache prefix drift role=%s%s session=%s "
                    "prev=%s now=%s — auto-cache will miss this call.",
                    role.value, _family_note,
                    _sid[:8] if _sid else "?",
                    _last_hash[:8], _prefix_hash[:8],
                )
                # Phase 3(b) — diff the prefix against the prior snapshot
                # so post-mortems can SEE what changed. The hash-only
                # event lets you grep for drift but tells you nothing
                # about the cause — so most teams have learned to
                # ignore it. Capture the first changed line index + a
                # short snippet of the new prefix at that offset.
                # All-best-effort: any error here downgrades silently
                # to the hash-only emit below.
                _diff_payload: dict[str, Any] = {}
                try:
                    _prev_snapshot = self._prefix_snapshots.get(_drift_key)
                    if _prev_snapshot is not None:
                        new_snapshot = _serialize_prefix_for_diff(
                            messages, n_stable=stable_messages,
                        )
                        _diff_payload = _summarize_prefix_diff(
                            old=_prev_snapshot, new=new_snapshot,
                        )
                except Exception:  # noqa: BLE001
                    _diff_payload = {}
                if emit_event is not None:
                    try:
                        emit_event(
                            "cache_prefix_drift",
                            role=role.value,
                            cache_family=_drift_family,
                            session_id=_sid,
                            prev_hash=_last_hash[:8],
                            now_hash=_prefix_hash[:8],
                            **_diff_payload,
                        )
                    except Exception:  # noqa: BLE001
                        pass
            self._prefix_hashes[_drift_key] = _prefix_hash
            # Stash a string snapshot of the new prefix so the NEXT
            # call can diff against it without re-serialising both
            # sides.
            try:
                self._prefix_snapshots[_drift_key] = (
                    _serialize_prefix_for_diff(messages, n_stable=stable_messages)
                )
            except Exception:  # noqa: BLE001
                pass
        except _SkipDriftDetection:
            pass  # JUDGMENT + CODE_REVIEWER intentionally skip drift tracking.
        except Exception as exc:  # noqa: BLE001 — drift telemetry must never block dispatch
            logger.debug("[gateway] prefix drift check skipped: %s", exc)

        # Pre-flight context window guardrail
        messages = await check_context_window(
            messages,
            spec,
            threshold_pct=self.config.context_window_threshold_pct,
        )

        # Pre-flight budget estimate (P1.4). The post-call guard at the top
        # of dispatch refuses calls when the budget is already <= 0, but it
        # doesn't catch the "budget is positive but the next call costs more
        # than it" case — a single big planning call could overspend by its
        # own cost. We compute a rough projected cost from message length
        # plus a reserve for the response and refuse early if it would push
        # us past the hard cap. Input tokens are counted with a real
        # tokenizer when tiktoken is installed (accurate for OpenAI/DeepSeek,
        # close proxy otherwise) and fall back to chars/4; a fixed 4k output
        # reserve keeps the estimate on the safe side — better to refuse a
        # borderline call than overspend the cap silently.
        # Hoisted out of the try below: the unread-attempt charge needs the
        # prompt size even when the pre-flight estimate itself fell over, and
        # a NameError there would turn a billing miss into a crash.
        _est_prompt_tokens = 0
        try:
            est_input_tokens = max(1, sum(
                count_text_tokens(m.get("content", ""))
                if isinstance(m.get("content", ""), str) else 0
                for m in messages
            ))
            _est_prompt_tokens = est_input_tokens
            est_output_tokens = 4000  # pessimistic reserve for the response
            # Same rate resolution as the post-hoc billing path, so a call
            # cannot be waved through by an estimate that prices it off-peak
            # and then charged at the peak rate. Cache hits are deliberately
            # NOT modelled here: assuming a hit we have not had would
            # under-estimate, and the point of this gate is to be
            # conservative.
            _est_rates = spec.rates_at()
            est_cost = (
                (est_input_tokens / 1_000_000.0) * _est_rates.input_per_1m
                + (est_output_tokens / 1_000_000.0) * _est_rates.output_per_1m
            )
            if est_cost > budget_remaining_usd:
                raise BudgetTooLowError(
                    "Pre-flight estimate $%.4f exceeds remaining budget $%.4f "
                    "for role=%s model=%s (est_input_tokens=%d). Aborting "
                    "before dispatch to keep the hard cap honest."
                    % (est_cost, budget_remaining_usd, role.value, model_key, est_input_tokens)
                )
            # Early warning when we land within 20% of the cap. Helps the
            # operator notice they're approaching the wall before HITL fires.
            if budget_remaining_usd > 0 and est_cost > self.config.refuse_if_est_cost_fraction_over * budget_remaining_usd:
                logger.warning(
                    "[gateway] Pre-flight estimate $%.4f is within 20%% of remaining "
                    "budget $%.4f (role=%s, model=%s). Consider raising the cap or "
                    "switching to a cheaper model.",
                    est_cost, budget_remaining_usd, role.value, model_key,
                )
        except BudgetTooLowError:
            raise
        except Exception as exc:  # noqa: BLE001 — estimate must never block valid calls
            logger.debug("[gateway] Pre-flight cost estimate failed: %s", exc)

        # Per-role max_tokens ceiling. Inject only when the caller hasn't
        # passed one explicitly, so one-shot call sites can still override
        # (e.g. summarizer prompts that want a hard 1024 cap regardless of
        # global config). The default per-role values come from
        # llm_dispatch.max_tokens_per_role in config.json; see
        # Gateway._max_tokens_for for resolution order. When the resolver
        # returns None ("no limit"), we skip injection entirely so the
        # provider's own per-request output cap applies.
        if "max_tokens" not in llm_kwargs:
            resolved_max_tokens = self._max_tokens_for(role)
            if resolved_max_tokens is not None:
                llm_kwargs["max_tokens"] = resolved_max_tokens

        # Execute with retry/backoff
        logger.info(
            "[gateway] Dispatching to %s (role=%s, thinking=%s, max_tokens=%s).",
            model_key, role.value, thinking,
            llm_kwargs.get("max_tokens", "unlimited"),
        )

        import time as _time
        _dispatch_start = _time.monotonic()
        # Wall-clock twin of _dispatch_start. The monotonic clock cannot be
        # mapped to a UTC hour, and the rate column depends on the hour: a
        # call that starts off-peak and returns after the boundary is billed
        # off-peak, so the log label has to resolve against the start too or
        # it will contradict the charge.
        _sent_at_for_log = _dt.datetime.now(_dt.UTC)

        # --- Compelled tool_choice: learn-and-downgrade ---
        # If this (model, thinking) pair already refused a compelled choice
        # this session, skip straight to "auto" rather than paying for the
        # rejection again.
        from harness.tool_schemas import TOOL_CHOICE_AUTO as _TC_AUTO
        _tc_key = (model_key, bool(thinking))
        _tc = effective_tool_choice
        if (
            _tc is not None and _tc != _TC_AUTO
            and _tc_key in self._forced_tool_choice_unsupported
        ):
            logger.debug(
                "[gateway] tool_choice=%r pre-downgraded to 'auto': %s "
                "refused a compelled choice earlier this session.",
                _tc, model_key,
            )
            _tc = _TC_AUTO

        # Strict tools: same learn-and-downgrade contract.
        from harness.tool_schemas import strip_strict as _strip_strict
        _tools = effective_tools
        if _tools and model_key in self._strict_tools_unsupported:
            _tools = _strip_strict(_tools)

        async def _call() -> LLMResponse:
            nonlocal _tc, _tools
            _kw = dict(
                messages=messages,
                thinking=thinking,
                # Per-role, config-controlled HTTP timeout (resolved fresh here
                # so a fallback re-dispatch re-resolves for its own role rather
                # than inheriting a stale value via llm_kwargs).
                request_timeout=self._request_timeout_for(role),
                **llm_kwargs,
            )
            async def _bounded(**kw: Any) -> LLMResponse:
                """One billable attempt: deadline, phase mark, and charge.

                The deadline itself lives in ``_bounded_attempt``; this
                closure exists to bracket that call with the two things
                that are per-attempt rather than per-dispatch -- the stall
                watchdog's phase mark and the charge for an attempt whose
                response we never read.
                """
                from harness.stall_watchdog import mark_phase

                _deadline = self._total_timeout_for(role)
                # Phase marks are what let a stall dump say whether the
                # provider call is still open or already returned -- the exact
                # question run 01a1790b could not be answered from its log.
                mark_phase(f"provider_call({model_key})")
                # EVERY attempt passes through here -- the first one, the
                # strict-downgrade retry, the tool_choice-downgrade retry, and
                # each round retry_with_backoff drives. So this is the one
                # place that can see an attempt the provider billed and we
                # never read. Charging any further out would miss the retries;
                # charging inside _bounded_attempt would miss nothing today but
                # would tie the charge to the deadline rather than to the
                # attempt.
                _attempt_sent_at = _dt.datetime.now(_dt.UTC)
                try:
                    return await self._bounded_attempt(
                        provider, kw, deadline=_deadline, role=role,
                        model_key=model_key,
                    )
                except BaseException as _billed_exc:
                    self._charge_unread_attempt(
                        exc=_billed_exc,
                        role=role,
                        model_key=model_key,
                        spec=provider.spec,
                        est_prompt_tokens=_est_prompt_tokens,
                        sent_at=_attempt_sent_at,
                    )
                    raise

            try:
                return await _bounded(
                    tools=_tools, tool_choice=_tc, **_kw,
                )
            except Exception as exc:  # noqa: BLE001 — re-raised unless it is OURS
                # Strict first: a strict rejection names the tool schema and
                # would otherwise be misread as a tool_choice problem, since
                # some bodies mention both.
                if (
                    _tools and any(t.get("strict") for t in _tools)
                    and _is_strict_tool_rejection(exc)
                ):
                    self._strict_tools_unsupported.add(model_key)
                    logger.warning(
                        "[gateway] %s rejected strict-mode tools. Retrying "
                        "once without strict and remembering it for this "
                        "session. Tool arguments are no longer schema-"
                        "guaranteed — validate them on receipt.",
                        model_key,
                    )
                    _tools = _strip_strict(_tools)
                    return await _bounded(
                        tools=_tools, tool_choice=_tc, **_kw,
                    )
                if _tc is None or _tc == _TC_AUTO:
                    raise
                if not _is_forced_tool_choice_rejection(exc):
                    raise
                # Any provider may refuse to be compelled — some always,
                # some only in thinking mode, some for reasons not yet
                # documented anywhere. Rather than require a verified
                # capability matrix (impossible on a platform where the
                # user picks the model), learn it here and carry on with
                # the tools still attached. The caller loses the guarantee,
                # not the request — so the caller's fallback path must stay
                # live whenever it passes a compelled tool_choice.
                self._forced_tool_choice_unsupported.add(_tc_key)
                logger.warning(
                    "[gateway] %s refused tool_choice=%r (%s). Retrying once "
                    "with 'auto' and remembering it for this session. The "
                    "structural guarantee is GONE for this call — the "
                    "caller's fallback path must handle a prose answer.",
                    model_key, _tc,
                    "thinking on" if thinking else "thinking off",
                )
                _tc = _TC_AUTO
                return await _bounded(
                    tools=_tools, tool_choice=_tc, **_kw,
                )

        # P1.9: instrument the retry path so a 429/503 burst that exhausts
        # retries gets recorded for the circuit breaker. Non-rate-limit
        # exceptions propagate unchanged.
        #
        # Audit §4.2: count EVERY 429 we encounter, not just full
        # exhaustion. The rate_limit_observer hook fires per-429 inside
        # retry_with_backoff so the breaker can trip on much shorter
        # bursts than the old (3 fully-exhausted dispatches) threshold
        # ever permitted (effectively ~18 actual 429s with max_retries=5).
        # Per-provider observer binding (2026-07-10): the callback needs
        # to know WHICH provider took the 429 so it goes into the right
        # circuit bucket. Bind the current provider name here.
        _current_provider = provider.spec.provider or self._provider_from_model_key(model_key)

        def _observer() -> None:
            self._record_rate_limit_failure(_current_provider)

        try:
            response = await retry_with_backoff(
                _call,
                max_retries=self.config.max_retries,
                base_delay=self.config.base_delay,
                max_delay=self.config.retry_max_delay_seconds,
                max_total_seconds=self.config.retry_max_total_seconds,
                rate_limit_observer=_observer,
            )
        except httpx.HTTPStatusError as exc:
            try:
                status = int(exc.response.status_code)
            except Exception:  # noqa: BLE001
                status = 0
            if status in (502, 503, 504):
                # The provider's front door is down after the retries were
                # spent: nothing about the prompt is wrong. Infrastructure.
                self._record_rate_limit_failure(_current_provider)
                return await self._infra_recover(
                    kind=_infra.KIND_NETWORK,
                    detail=f"{model_key}: provider answered HTTP {status} after retries",
                    provider=provider, role=role, cause=exc,
                    redispatch=lambda: self.dispatch(
                        messages=messages, role=role,
                        budget_remaining_usd=budget_remaining_usd,
                        force_local=force_local, model_override=model_override,
                        tools=tools, tool_choice=tool_choice,
                        cache_family=cache_family,
                        stable_messages=stable_messages,
                        _thinking_override=_thinking_override, **llm_kwargs,
                    ),
                )
            if status == 429 or status >= 500:
                # _record_rate_limit_failure may have already been called
                # via the observer hook above; one extra record on full
                # exhaustion is fine — the deque is bounded.
                self._record_rate_limit_failure(_current_provider)
                raise
            # 4xx-except-429: fundamentally a configuration error — auth
            # failure, unknown model, malformed schema, etc. These will
            # NEVER succeed on retry, so retry_with_backoff already
            # bubbled them out. But node-level ``except Exception``
            # catch-alls (repair_node, patching_node, review_node)
            # swallow httpx.HTTPStatusError and silently loop back
            # through the router, which spins the repair budget at
            # ~15s/round until it exhausts. Translate to
            # ``HarnessConfigError`` (BaseException) so the loop
            # aborts and the operator sees the actual error message.
            # Origin: 2026-07-09 session 8de42605 burned ~9 repair
            # rounds on a 404 for a mistyped Gemini model ID.
            if 400 <= status < 500:
                try:
                    body = exc.response.text[:800]
                except Exception:  # noqa: BLE001
                    body = "<unreadable>"
                # Log the body BEFORE raising: the HarnessConfigError text
                # goes to stderr, but the structured JSONL log (which the
                # operator greps post-mortem) otherwise only captures
                # httpx's bare "HTTP 400" request line. Origin: 2026-07-18
                # lumina resume — an empty-user-turn 400 needed a debug-dump
                # dig because the response body was never logged.
                logger.error(
                    "[gateway] Provider %r returned HTTP %s for model %r. "
                    "Response body: %s",
                    provider.spec.provider, status, model_key, body,
                )
                # Credentials or balance: the account, not the request, is what
                # is wrong. Waiting cannot fix it and neither can a repair
                # round, but the work done so far is worth keeping — suspend so
                # `teane resume` continues once the key/balance is fixed.
                if status in (401, 402) or re.search(
                    r"insufficient[ _]balance|quota exceeded|billing", body, re.I,
                ):
                    raise _infra.InfrastructureUnavailable(
                        _infra.KIND_ACCOUNT,
                        f"{provider.spec.provider} returned HTTP {status} for "
                        f"{model_key}: {body[:300]}",
                        node=f"llm:{role.value}",
                    ) from exc
                raise HarnessConfigError(
                    f"Provider {provider.spec.provider!r} returned HTTP {status} "
                    f"for model {model_key!r}. This is a configuration error "
                    f"(auth, unknown model, malformed request) — no retry will "
                    f"help. Response body: {body}"
                ) from exc
            raise
        except (
            httpx.ConnectTimeout, httpx.PoolTimeout, httpx.ConnectError,
            httpx.ReadError, httpx.WriteError, httpx.RemoteProtocolError,
        ) as exc:
            # NETWORK failure surviving fast retries (can't establish / hold a
            # connection). Rule 1: network → wait ~a minute and retry the
            # PRIMARY (transient network usually clears) before failing over.
            response = None
            cooloffs = self.config.network_cooloff_attempts
            while cooloffs > 0 and response is None:
                cooloffs -= 1
                cool = self.config.retry_network_cooloff_seconds
                logger.warning(
                    "[gateway] Network error for role=%s model=%s after fast "
                    "retries (%s). Cooling off %.0fs then retrying primary.",
                    role.value, model_key, type(exc).__name__, cool,
                )
                if cool > 0:
                    await asyncio.sleep(cool)
                try:
                    response = await retry_with_backoff(
                        _call,
                        max_retries=self.config.max_retries,
                        base_delay=self.config.base_delay,
                        max_delay=self.config.retry_max_delay_seconds,
                        max_total_seconds=self.config.retry_max_total_seconds,
                        rate_limit_observer=_observer,
                    )
                except (
                    httpx.TimeoutException, httpx.ConnectError, httpx.ReadError,
                    httpx.WriteError, httpx.RemoteProtocolError,
                ) as exc2:
                    exc = exc2
                    response = None
            if response is None:
                # Persistent network failure that survived the cool-off. A
                # configured fallback model lives on a different provider and
                # may still be reachable, so try it first. Otherwise this is
                # INFRASTRUCTURE, not a model problem: wait for the network in
                # place, then suspend (ADR-0011). It must never become an empty
                # response that the repair loop reads as a code defect.
                _fb_model, _ = self._role_fallback(role)
                if (
                    self.config.fallback_on_timeout and model_override is None
                    and not force_local and _fb_model and _fb_model != model_key
                ):
                    return await self._fallback_dispatch(
                        reason=(
                            f"primary unreachable after network cool-off "
                            f"({type(exc).__name__})"
                        ),
                        role=role, model_key=model_key, model_override=model_override,
                        force_local=force_local, messages=messages,
                        budget_remaining_usd=budget_remaining_usd, accumulated_cost=0.0,
                        tools=tools, cache_family=cache_family, llm_kwargs=llm_kwargs,
                stable_messages=stable_messages,
                    )
                return await self._infra_recover(
                    kind=_infra.KIND_NETWORK,
                    detail=(
                        f"{model_key}: {type(exc).__name__} after fast retries and "
                        f"a network cool-off — {exc}"
                    ),
                    provider=provider, role=role, cause=exc,
                    redispatch=lambda: self.dispatch(
                        messages=messages, role=role,
                        budget_remaining_usd=budget_remaining_usd,
                        force_local=force_local, model_override=model_override,
                        tools=tools, tool_choice=tool_choice,
                        cache_family=cache_family,
                        stable_messages=stable_messages,
                        _thinking_override=_thinking_override, **llm_kwargs,
                    ),
                )
        except (httpx.ReadTimeout, httpx.WriteTimeout) as exc:
            # LLM-RESPONSE failure: the connection is fine but the model
            # produced nothing within the (generous, per-role) request timeout —
            # it is stuck on this prompt. Rule 2: LLM issue → use the fallback
            # model for THIS call (reverts to primary next round). Both
            # non-responsive → HITL (handled inside _fallback_dispatch).
            #
            # But a read that hangs because the NETWORK is down (lumina
            # 2026-11-30: one call sat 15 minutes while DNS was dead) is not a
            # model stuck on a prompt. Probe before blaming the model; when the
            # network is the cause this is infrastructure (ADR-0011).
            _host = _infra.provider_host(
                provider.spec.provider, provider.spec.api_base_url)
            _net_ok, _ = await _infra.probe_network([_host] if _host else None)
            if not _net_ok:
                return await self._infra_recover(
                    kind=_infra.KIND_NETWORK,
                    detail=(
                        f"{model_key}: {type(exc).__name__} and the network probe "
                        f"also fails — {exc}"
                    ),
                    provider=provider, role=role, cause=exc,
                    redispatch=lambda: self.dispatch(
                        messages=messages, role=role,
                        budget_remaining_usd=budget_remaining_usd,
                        force_local=force_local, model_override=model_override,
                        tools=tools, tool_choice=tool_choice,
                        cache_family=cache_family,
                        stable_messages=stable_messages,
                        _thinking_override=_thinking_override, **llm_kwargs,
                    ),
                )
            if not self.config.fallback_on_timeout:
                raise
            # Returns dispatch's (response, budget) tuple, already fully
            # post-processed — return directly rather than re-run the guards.
            return await self._fallback_dispatch(
                reason=(
                    f"read-timeout — model silent past request timeout "
                    f"({type(exc).__name__})"
                ),
                role=role, model_key=model_key, model_override=model_override,
                force_local=force_local, messages=messages,
                budget_remaining_usd=budget_remaining_usd, accumulated_cost=0.0,
                tools=tools, cache_family=cache_family, llm_kwargs=llm_kwargs,
                stable_messages=stable_messages,
            )

        # Empty-content guard (P1.5). retry_with_backoff handles transport
        # failures (429 / 5xx / connection) but not "200 OK with empty
        # content body" — that surface as a silent success. Retry up to two
        # extra times on a fresh dispatch before giving up; if still empty,
        # raise EmptyLLMResponseError so the caller (repair / HITL router)
        # can short-circuit to a clear operator message instead of wasting
        # three repair iterations.
        #
        # B6 caveat: in native tool-use mode the model can legitimately
        # emit a tool-only turn (zero text, one or more ``tool_use``
        # blocks). ``response.tool_calls`` carries those — treat the
        # response as non-empty even when ``content`` is blank.
        def _is_empty(r: LLMResponse) -> bool:
            if r.tool_calls:
                return False
            return r.content is None or (
                isinstance(r.content, str) and not r.content.strip()
            )

        # Track cumulative cost across empty-retries (audit §4.4). The
        # provider charges for every attempt server-side; the earlier
        # code deducted only the LAST response's cost so up to 2x of
        # the cost-per-call slipped past the local budget enforcer.
        accumulated_cost = float(getattr(response.usage, "cost_usd", 0.0) or 0.0)
        empty_retry_attempts = self.config.empty_content_retries
        # An empty response with finish_reason=="length" is a TRUNCATION, not a
        # provider null: the model used its whole max_tokens output budget
        # (e.g. reasoning-by-default chain-of-thought — lumina 01a00fdc: 135k
        # reasoning chars, 0 content) before emitting content or a tool_call.
        # Retrying the IDENTICAL request just truncates identically, and the
        # continuation loop can't help when there is zero content to continue
        # from — so skip the futile null-retries and route straight to the
        # fallback model, with a diagnostic that names the real cause.
        if _is_empty(response) and getattr(response, "finish_reason", "") == "length":
            logger.warning(
                "[gateway] Empty response from %s role=%s is a LENGTH TRUNCATION "
                "(finish_reason=length, %d reasoning chars, %d tokens_out) — the "
                "model spent its output budget without emitting content/tool_calls. "
                "Skipping identical retries (they truncate identically). A "
                "reasoning-suppressed re-dispatch follows when the model honours "
                "suppress_reasoning_when_off; if it does not, set that flag for "
                "it in the model registry — otherwise there is no recovery and "
                "the role's fallback is its own primary.",
                response.model, role.value,
                len(getattr(response, "reasoning_content", "") or ""),
                getattr(response.usage, "output_tokens", 0),
            )
            empty_retry_attempts = 0
        last_retry_exc: Optional[BaseException] = None

        # --- The retry that is NOT identical ------------------------------
        # An empty response with finish_reason=="length" is the model spending
        # its whole output budget on chain-of-thought. The block above is right
        # to refuse repeating the identical call, but "routing to fallback" has
        # nowhere to go: every role's fallback is its own primary. Both
        # lumina 01a1de12 and 01a21907 died exactly here, on the run's FIRST
        # call, after ~120k reasoning chars and zero content.
        #
        # So re-dispatch with reasoning SUPPRESSED — the same budget, spent on
        # the answer instead of the deliberation. Gated on the model actually
        # honouring ``suppress_reasoning_when_off``: without it, thinking=False
        # merely omits the parameter and a reasoning-by-default model keeps
        # reasoning, so the retry would truncate identically and the existing
        # warning's advice (set the flag) is the real remedy.
        _suppress_left = self.config.empty_truncation_suppress_retries
        while (
            _suppress_left > 0
            and _is_empty(response)
            and getattr(response, "finish_reason", "") == "length"
            and thinking
            and getattr(
                getattr(provider, "spec", None),
                "suppress_reasoning_when_off", False,
            )
        ):
            # Preserve the truncated response: its reasoning_content is the
            # only evidence of what the budget went on, and the end-of-dispatch
            # dump only ever sees the final one.
            try:
                await self._dump_llm_call_to_disk(
                    messages=messages, response=response, role=role,
                    cost_usd=float(
                        getattr(response.usage, "cost_usd", 0.0) or 0.0
                    ),
                    elapsed_ms=0,
                    note="length truncation (pre reasoning-suppressed retry)",
                )
            except Exception as exc:  # noqa: BLE001 — dump must never break dispatch
                logger.debug("[gateway] truncation dump skipped: %s", exc)
            _suppress_left -= 1
            logger.warning(
                "[gateway] Re-dispatching %s role=%s with reasoning SUPPRESSED "
                "after a length truncation (%d reasoning chars, no content). "
                "%d suppression retry(ies) left.",
                model_key, role.value,
                len(getattr(response, "reasoning_content", "") or ""),
                _suppress_left,
            )
            # ``_call`` reads ``thinking`` at call time, so this is what makes
            # the next attempt different.
            thinking = False
            # Re-derive the compelled-choice decision for the (model, False)
            # bucket. The memo is keyed on (model, thinking), and a compelled
            # choice REFUSED in thinking mode is typically ACCEPTED with
            # thinking off — which matters here, because the caller compelled a
            # tool for a reason (decomposition compels submit_decomposition,
            # and that tool call IS the payload we are missing).
            _tc_key = (model_key, False)
            _tc = effective_tool_choice
            if (
                _tc is not None and _tc != _TC_AUTO
                and _tc_key in self._forced_tool_choice_unsupported
            ):
                _tc = _TC_AUTO
            try:
                response = await retry_with_backoff(
                    _call,
                    max_retries=self.config.max_retries,
                    base_delay=self.config.base_delay,
                    rate_limit_observer=_observer,
                )
                accumulated_cost += float(
                    getattr(response.usage, "cost_usd", 0.0) or 0.0
                )
            except Exception as exc:  # noqa: BLE001 — surface the real failure
                last_retry_exc = exc
                logger.warning(
                    "[gateway] Reasoning-suppressed retry raised: %s", exc,
                )
                break
            if not _is_empty(response):
                logger.info(
                    "[gateway] Reasoning-suppressed retry RECOVERED the call "
                    "(finish=%s, tokens_out=%d, tool_calls=%d).",
                    getattr(response, "finish_reason", "?"),
                    getattr(response.usage, "output_tokens", 0),
                    len(getattr(response, "tool_calls", None) or []),
                )
        while _is_empty(response) and empty_retry_attempts > 0:
            logger.warning(
                "[gateway] Provider returned empty content (model=%s role=%s). "
                "Retrying (%d remaining).",
                response.model, role.value, empty_retry_attempts,
            )
            # Capture the empty response before the retry discards it — its
            # reasoning_content / finish_reason / tool_calls are the only
            # evidence of WHY the provider returned nothing (a confused model
            # that reasoned then quit vs a hard provider null). The end-of-
            # dispatch dump only ever sees the FINAL (post-fallback) response.
            try:
                await self._dump_llm_call_to_disk(
                    messages=messages, response=response, role=role,
                    cost_usd=float(getattr(response.usage, "cost_usd", 0.0) or 0.0),
                    elapsed_ms=0,
                    note=f"empty-content retry ({empty_retry_attempts} left)",
                )
            except Exception as exc:  # noqa: BLE001 — dump must never break dispatch
                logger.debug("[gateway] empty-response dump skipped: %s", exc)
            empty_retry_attempts -= 1
            try:
                response = await retry_with_backoff(
                    _call,
                    max_retries=self.config.max_retries,
                    base_delay=self.config.base_delay,
                    rate_limit_observer=_observer,
                )
                accumulated_cost += float(getattr(response.usage, "cost_usd", 0.0) or 0.0)
            except Exception as exc:  # noqa: BLE001 — captured below so the
                # operator sees the real failure (rate-limit / 5xx) rather
                # than the downstream "empty content" symptom that masked it.
                last_retry_exc = exc
                logger.warning(
                    "[gateway] Empty-retry call raised %s: %s — falling through to empty handler.",
                    type(exc).__name__, exc,
                )
                break

        if _is_empty(response):
            # The last attempt is still empty and about to be abandoned for the
            # fallback model — capture it too (the retry loop only dumps the
            # attempts it discards *before* re-calling, not this final one).
            try:
                await self._dump_llm_call_to_disk(
                    messages=messages, response=response, role=role,
                    cost_usd=float(getattr(response.usage, "cost_usd", 0.0) or 0.0),
                    elapsed_ms=0,
                    note="empty-content final (pre-fallback)",
                )
            except Exception as exc:  # noqa: BLE001 — dump must never break dispatch
                logger.debug("[gateway] empty-response dump skipped: %s", exc)
            try:
                from harness.observability import log_failure
                log_failure(
                    "llm_empty_response",
                    role=role.value if hasattr(role, "value") else str(role),
                    model=getattr(response, "model", ""),
                    underlying_error=type(last_retry_exc).__name__ if last_retry_exc else "",
                )
            except Exception:  # noqa: BLE001
                pass
            # Auto-fallback: the primary produced nothing usable after retries,
            # so try the configured ``<role>_fallback`` model once before
            # surfacing to HITL — that is exactly what a fallback is for
            # (lumina 019fff37: deepseek-v4-pro returned empty patching
            # responses for ~7 min each while the kimi-k3 fallback sat idle).
            # Guard on ``model_override is None`` so a fallback attempt (which
            # sets model_override) never recurses into a second fallback.
            _fb_model, _fb_thinking = self._role_fallback(role)
            if (model_override is None and not force_local
                    and _fb_model and _fb_model != model_key):
                logger.warning(
                    "[gateway] Primary %s returned empty content for role=%s "
                    "after retries; falling back to %s.",
                    model_key, role.value, _fb_model,
                )
                return await self.dispatch(
                    messages=messages,
                    role=role,
                    budget_remaining_usd=max(
                        0.0, budget_remaining_usd - accumulated_cost),
                    force_local=force_local,
                    model_override=_fb_model,
                    tools=tools,
                    cache_family=cache_family,
                    stable_messages=stable_messages,
                    _thinking_override=_fb_thinking,
                    **llm_kwargs,
                )
            if last_retry_exc is not None:
                # Surface the actual transport / rate-limit failure
                # rather than the downstream "empty content" symptom.
                # Chaining preserves the symptom for debugging while
                # presenting the real cause as the proximate exception.
                raise EmptyLLMResponseError(
                    f"Provider returned empty content for role={role.value} "
                    f"after retry raised {type(last_retry_exc).__name__}: "
                    f"{last_retry_exc}. Surface to HITL rather than looping."
                ) from last_retry_exc
            raise EmptyLLMResponseError(
                f"Provider returned empty content for role={role.value} model="
                f"{getattr(response, 'model', '?')} after empty-retry exhaustion. "
                f"This commonly indicates a content filter, an exhausted token "
                f"budget on the provider side, or a malformed prompt. Surface to "
                f"HITL rather than looping."
            )

        # Deduct cost from budget — use the accumulated sum across any
        # empty-retries (audit §4.4) so the operator's hard cap isn't
        # silently breached by partial-failure tails. Clamp the post-call
        # budget at zero rather than letting it go negative — negative
        # values used to surface in the dashboard as a negative dollar
        # figure even though the next dispatch correctly refuses at <=0.
        # The provider call is behind us. Everything from here to the return
        # is harness work -- accounting, the session tracker, the on-disk dump
        # -- and a stall in it looks exactly like a stall in the provider call
        # from the log's point of view. Name it so a dump can tell them apart.
        from harness.stall_watchdog import mark_phase as _mark_phase
        _mark_phase("post_response")

        cost = accumulated_cost or response.usage.cost_usd
        new_budget = max(0.0, budget_remaining_usd - cost)
        elapsed_ms = round((_time.monotonic() - _dispatch_start) * 1000)

        # Canonical session tracker (impossible to bypass — every dispatch
        # lands here). Stamp the billed total onto response.usage first so
        # the per-model/per-stage rollups reflect the true charge across
        # any empty-retry tail rather than just the last call's cost.
        response.usage.cost_usd = cost
        self.aggregate_tokens(self.session_tracker, response.usage, role=role)

        # ``prompt`` is the whole prompt (what a provider dashboard shows);
        # ``billed_in`` is the full-rate slice left after cache hits. Printing
        # only one of them is how the cache's effect became invisible in the
        # log: a 200k prompt at a 79% hit rate bills like a 42k one.
        logger.info(
            "[gateway] Response received. model=%s prompt=%d (billed_in=%d "
            "cache_hit=%d) tokens_out=%d cost=$%.6f%s budget_left=$%.4f",
            response.model,
            response.usage.prompt_tokens,
            response.usage.input_tokens,
            response.usage.cached_tokens,
            response.usage.output_tokens,
            cost,
            " @peak" if provider.spec.rates_at(_sent_at_for_log).is_peak else "",
            new_budget,
        )

        try:
            from harness.observability import emit_event
            emit_event(
                "llm_call",
                model=response.model,
                role=role.value,
                # tokens_in is the CANONICAL full-rate slice (cache misses
                # only) — metrics.cache_hit_rate divides by
                # cached + tokens_in and needs them disjoint. prompt_tokens
                # carries the total for anything that wants prompt size.
                tokens_in=response.usage.input_tokens,
                prompt_tokens=response.usage.prompt_tokens,
                tokens_out=response.usage.output_tokens,
                cached_tokens=response.usage.cached_tokens,
                cache_creation_tokens=response.usage.cache_creation_tokens,
                cost_usd=cost,
                unread_attempt_debt_usd=_unread_debt,
                budget_remaining_usd=new_budget,
                elapsed_ms=elapsed_ms,
                finish_reason=response.finish_reason,
            )
        except Exception:  # noqa: BLE001 — observability must never break dispatch
            pass

        # Universal per-call debug dump: persist input messages + response
        # text to ~/.harness/debug/<sid>_<seqno>_<role>_<model>.txt when
        # debug.dump_llm_calls is true. Captures EVERY role (planning,
        # patching, repair, doc/code review, test gen, discovery, etc.) so
        # future analysis has the exact bytes the LLM saw and produced.
        # See _dump_llm_call_to_disk for the format. Best-effort.
        try:
            await self._dump_llm_call_to_disk(
                messages=messages,
                response=response,
                role=role,
                cost_usd=cost,
                elapsed_ms=elapsed_ms,
            )
        except Exception as exc:  # noqa: BLE001 — dump must never break dispatch
            logger.debug("[gateway] LLM-call dump skipped: %s", exc)

        # ADR-0008 action item 2: does this call USE the spec region it was
        # handed? Measurement only — no prompt or response is altered — and
        # gated by debug.measure_spec_usage (default false). The ADR's premise
        # is that the loop nodes carry the requirement bodies without reading
        # them; that was established by reading code, so it is measured on a
        # real run before anything is trimmed. See harness/spec_usage.py.
        if bool(getattr(self.config, "measure_spec_usage", False)):
            from harness import spec_usage
            spec_usage.maybe_emit(
                messages=messages,
                response_text=getattr(response, "content", "") or "",
                role=role,
                cache_family=cache_family,
            )

        # Truncation is the one failure that looks like success to a
        # caller that only reads ``content``. Ten of the eleven dispatch
        # sites in this codebase never check ``finish_reason``, and nine of
        # those parse JSON — where a cut-off response is not an error but
        # silent corruption. lumina-run8-20260916-2043 burned three
        # 32,768-token regenerations this way, and decomposition can fail
        # validation for the same reason while reporting "invalid_json".
        #
        # Changing control flow in every caller risks the paths that work.
        # Making the event impossible to MISS costs nothing: one warning at
        # the choke point, naming the role and family so a run trace shows
        # exactly which call was cut off.
        if response.truncated:
            logger.warning(
                "[gateway] TRUNCATED response: role=%s family=%s model=%s "
                "hit the output cap (%d chars, %s tokens). The model did "
                "not finish writing — if this call parses structured "
                "output, the remedy is to ask for LESS, not to ask again. "
                "See gateway.truncation_nudge().",
                getattr(role, "value", role), cache_family or "-",
                getattr(response, "model", "?"),
                len(response.content or ""),
                (response.usage or {}).get("output_tokens", "?")
                if isinstance(response.usage, dict) else "?",
            )
            try:
                from harness.observability import emit_event as _emit_trunc
                _emit_trunc(
                    "llm_response_truncated",
                    role=str(getattr(role, "value", role)),
                    family=cache_family or "",
                    chars=len(response.content or ""),
                )
            except Exception:  # noqa: BLE001 — telemetry must not block
                pass

        return response, new_budget

    def aggregate_tokens(
        self,
        tracker: dict[str, Any],
        usage: TokenUsage,
        role: Optional[Any] = None,
    ) -> dict[str, Any]:
        """
        Merge token usage from a single LLM call into the cumulative tracker.

        Args:
            tracker: The current token_tracker dict from AgentState.
            usage: The TokenUsage from a single LLMResponse.
            role: Optional NodeRole (or string) identifying the stage that
                spent this. When provided, accumulates into
                ``tracker["per_stage"][role]``. This is the observability
                substrate for per-stage budget sub-pools (C4): hard
                enforcement is a follow-up; today we emit per-stage
                tallies + soft warnings so the operator can see where
                budget actually goes. Callers that don't pass role get the
                same historical behaviour (no per-stage update).

        Returns:
            Updated tracker dict.
        """
        tracker["total_input_tokens"] = tracker.get("total_input_tokens", 0) + usage.input_tokens
        tracker["total_output_tokens"] = tracker.get("total_output_tokens", 0) + usage.output_tokens
        tracker["total_cached_tokens"] = tracker.get("total_cached_tokens", 0) + usage.cached_tokens
        tracker["total_cache_creation_tokens"] = (
            tracker.get("total_cache_creation_tokens", 0) + usage.cache_creation_tokens
        )
        tracker["total_cost_usd"] = tracker.get("total_cost_usd", 0.0) + usage.cost_usd

        # Per-model breakdown
        per_model: dict[str, dict[str, Any]] = tracker.setdefault("per_model", {})
        model_key = f"{usage.model_name}"
        if model_key not in per_model:
            per_model[model_key] = {
                "input_tokens": 0,
                "output_tokens": 0,
                "cached_tokens": 0,
                "cache_creation_tokens": 0,
                "cost_usd": 0.0,
            }
        per_model[model_key]["input_tokens"] += usage.input_tokens
        per_model[model_key]["output_tokens"] += usage.output_tokens
        per_model[model_key]["cached_tokens"] += usage.cached_tokens
        per_model[model_key].setdefault("cache_creation_tokens", 0)
        per_model[model_key]["cache_creation_tokens"] += usage.cache_creation_tokens
        per_model[model_key]["cost_usd"] += usage.cost_usd

        # Per-stage breakdown (additive — caller opt-in via the role param).
        if role is not None:
            role_key = role.value if hasattr(role, "value") else str(role)
            per_stage: dict[str, dict[str, Any]] = tracker.setdefault("per_stage", {})
            if role_key not in per_stage:
                per_stage[role_key] = {
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "cached_tokens": 0,
                    "cost_usd": 0.0,
                    "calls": 0,
                }
            per_stage[role_key]["input_tokens"] += usage.input_tokens
            per_stage[role_key]["output_tokens"] += usage.output_tokens
            per_stage[role_key]["cached_tokens"] += usage.cached_tokens
            per_stage[role_key]["cost_usd"] += usage.cost_usd
            per_stage[role_key]["calls"] += 1

        return tracker

    def track_embedding_call(
        self,
        model_key: str,
        prompt_tokens: int,
    ) -> float:
        """Account a ``/v1/embeddings`` call into the session tracker.

        Embeddings bypass ``dispatch`` (the call shape is different —
        no chat history, no role, no tool use), so without this helper
        their spend is invisible to every cost surface. We mirror the
        accounting tail of ``dispatch``: look up the model rate, build
        a ``TokenUsage``, aggregate into ``session_tracker`` (so the
        end-of-run summary and ``teane status`` see it), and emit an
        ``embedding_call`` observability event (so the JSONL replay
        in metrics.py / dashboard.py picks it up too).

        Returns the cost in USD. If the model isn't in the registry
        the call accounts at $0 and logs a warning rather than raising
        — embeddings must never break the index build.
        """
        spec = _MODEL_REGISTRY.get(model_key)
        if spec is None:
            logger.warning(
                "[gateway] No price spec for embedding model '%s' — "
                "accounting at $0. Add an entry to model_prices.json or "
                "register via config.models to track cost.",
                model_key,
            )
            cost = 0.0
        else:
            cost = (prompt_tokens / 1_000_000.0) * spec.rates_at().input_per_1m

        usage = TokenUsage(
            input_tokens=int(prompt_tokens),
            output_tokens=0,
            model_name=model_key,
            cost_usd=cost,
        )
        # role=None — embeddings aren't a graph node; we still want the
        # totals and per_model rollups but not a per_stage bucket.
        self.aggregate_tokens(self.session_tracker, usage, role=None)

        try:
            from harness.observability import emit_event
            emit_event(
                "embedding_call",
                model=model_key,
                tokens_in=int(prompt_tokens),
                tokens_out=0,
                cached_tokens=0,
                cache_creation_tokens=0,
                cost_usd=cost,
            )
        except Exception:  # noqa: BLE001 — telemetry must not block work
            pass

        return cost


# ---------------------------------------------------------------------------
# 13. Gateway Factory from Config
# ---------------------------------------------------------------------------

def _validate_routing_keys(
    model_routing: dict[str, Any],
    registered_models: set[str],
) -> None:
    """
    Validate that all model routing keys reference models that exist in the registry.

    If a routing key references a non-existent model, provide a helpful error message
    suggesting the closest matching registered model (fuzzy matching for typo detection).

    Args:
        model_routing: The model_routing section from config.
        registered_models: Set of model keys currently in the registry.

    Raises:
        ValueError: If any routing key references an unregistered model.
    """
    routing_keys = [
        ("planning_primary", model_routing.get("planning_primary", "")),
        ("planning_fallback", model_routing.get("planning_fallback", "")),
        ("patching_primary", model_routing.get("patching_primary", "")),
        ("repair_primary", model_routing.get("repair_primary", "")),
        ("repair_fallback", model_routing.get("repair_fallback", "")),
        ("doc_reviewer_primary", model_routing.get("doc_reviewer_primary", "")),
        ("doc_reviewer_fallback", model_routing.get("doc_reviewer_fallback", "")),
        ("code_reviewer_primary", model_routing.get("code_reviewer_primary", "")),
        ("code_reviewer_fallback", model_routing.get("code_reviewer_fallback", "")),
        ("decomposition_primary", model_routing.get("decomposition_primary", "")),
        ("decomposition_fallback", model_routing.get("decomposition_fallback", "")),
        ("decomposition_reviewer_primary", model_routing.get("decomposition_reviewer_primary", "")),
        ("decomposition_reviewer_fallback", model_routing.get("decomposition_reviewer_fallback", "")),
        ("ollama_local_model", model_routing.get("ollama_local_model", "")),
        ("ollama_local_backup", model_routing.get("ollama_local_backup", "")),
    ]

    errors: list[str] = []
    for routing_field, model_key in routing_keys:
        if not model_key:
            continue  # Empty string means not configured — skip
        if model_key not in registered_models:
            # Find closest matching registered model using character-level similarity
            suggestion = _find_closest_match(model_key, registered_models)
            if suggestion:
                errors.append(
                    f"  - {routing_field}: '{model_key}' is not registered. "
                    f"Did you mean '{suggestion}'?"
                )
            else:
                errors.append(
                    f"  - {routing_field}: '{model_key}' is not registered, "
                    f"and no similar models were found in the registry."
                )

    if errors:
        registered_list = "\n    ".join(sorted(registered_models)) if registered_models else "(none)"
        ollama_model = model_routing.get("ollama_local_model", "")

        if ollama_model:
            # Auto-fall back: point all misconfigured routing keys to local Ollama
            logger.error(
                "Model routing references %d unregistered model(s):\n%s\n\n"
                "  Registered models:\n    %s\n\n"
                "  Auto-falling back to local Ollama model '%s' for these roles. "
                "Fix the typos in .harness_config.json to restore remote model routing.",
                len(errors),
                "\n".join(errors),
                registered_list,
                ollama_model,
            )
            # Return — no exception. The caller will proceed with Ollama as ultimate fallback.
            return

        # No Ollama configured — log the error but don't crash;
        # individual dispatch calls will handle missing providers gracefully.
        logger.error(
            "Model routing references %d unregistered model(s):\n%s\n\n"
            "  Registered models:\n    %s\n\n"
            "  No ollama_local_model configured for auto-fallback. "
            "Dispatch will fail at runtime. Fix the typos in .harness_config.json.",
            len(errors),
            "\n".join(errors),
            registered_list,
        )


def _find_closest_match(target: str, candidates: set[str]) -> Optional[str]:
    """
    Find the closest matching string from a set of candidates using a simple
    similarity heuristic (shared prefix length + character overlap ratio).

    Returns the best match if the similarity score is above a threshold, else None.
    """
    if not candidates:
        return None

    target_lower = target.lower()
    best_match: Optional[str] = None
    best_score = 0.0

    for candidate in candidates:
        candidate_lower = candidate.lower()

        # Compute a simple similarity score:
        # 1. Shared prefix bonus (up to min length of both strings)
        prefix_len = 0
        for a, b in zip(target_lower, candidate_lower):
            if a == b:
                prefix_len += 1
            else:
                break

        # 2. Character set overlap (Jaccard-like)
        target_chars = set(target_lower)
        candidate_chars = set(candidate_lower)
        intersection = len(target_chars & candidate_chars)
        union = len(target_chars | candidate_chars)
        jaccard = intersection / union if union > 0 else 0.0

        # 3. Shared substring bonus (sliding window of length 3)
        substring_score = 0.0
        window = 3
        target_substrings = {target_lower[i:i+window] for i in range(max(0, len(target_lower) - window + 1))}
        candidate_substrings = {candidate_lower[i:i+window] for i in range(max(0, len(candidate_lower) - window + 1))}
        if target_substrings:
            substring_score = len(target_substrings & candidate_substrings) / len(target_substrings)

        # Combined score: prefix gets highest weight, then substring overlap, then Jaccard
        max_prefix = max(len(target_lower), len(candidate_lower))
        prefix_ratio = prefix_len / max_prefix if max_prefix > 0 else 0.0
        score = (prefix_ratio * 0.5) + (substring_score * 0.3) + (jaccard * 0.2)

        if score > best_score:
            best_score = score
            best_match = candidate

    # Only suggest if similarity is reasonably high (> 0.4)
    if best_score >= 0.4 and best_match is not None:
        return best_match
    return None


def _stall_watchdog_per_role(raw: Any) -> dict[str, float]:
    """``llm_dispatch.stall_watchdog_seconds_per_role`` as the gateway uses
    it: known role names to seconds in [0, 86400]. An entry that cannot be
    used is dropped with a warning, never silently (review of 2026-12-08: a
    misspelt role name left that role on the global watchdog unnoticed).
    ``teane`` config validation rejects the same entries up front."""
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        logger.warning(
            "[gateway] llm_dispatch.stall_watchdog_seconds_per_role must be an "
            "object of role name to seconds; got %s — ignored.", type(raw).__name__)
        return {}
    roles = {r.value for r in NodeRole}
    out: dict[str, float] = {}
    for key, value in raw.items():
        name = str(key)
        if name not in roles:
            logger.warning(
                "[gateway] llm_dispatch.stall_watchdog_seconds_per_role.%s is not "
                "a role (%s) — ignored.", name, ", ".join(sorted(roles)))
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
            logger.warning(
                "[gateway] llm_dispatch.stall_watchdog_seconds_per_role.%s must be "
                "a number of seconds >= 0; got %r — ignored.", name, value)
            continue
        out[name] = min(float(value), 86400.0)
    return out


def create_gateway_from_config(config_dict: dict[str, Any]) -> Gateway:
    """
    Build a Gateway instance from a .harness_config.json dictionary.

    Also registers any models defined in the 'models' section of the config,
    and validates that all routing keys reference registered models.

    Args:
        config_dict: Parsed JSON dict from .harness_config.json.

    Returns:
        Configured Gateway instance.

    Raises:
        ValueError: If routing keys reference unregistered models.
    """
    # Register models from the 'models' section
    register_models_from_config(config_dict)

    model_routing = config_dict.get("model_routing", {})

    # Validate routing keys against registered models (catches typos early)
    _validate_routing_keys(model_routing, set(_MODEL_REGISTRY.keys()))
    token_budget = config_dict.get("token_budget", {})
    node_throttle = config_dict.get("node_throttle", {})

    # Clamp review-cycle caps to [0, 5] so a misconfigured value cannot blow
    # past the safety budget. 0 is a valid runtime opt-out (suspends the
    # reviewer without clearing the model slot).
    def _clamp_cycles(raw: Any, default: int) -> int:
        try:
            value = int(raw)
        except (TypeError, ValueError):
            return default
        if value < 0:
            logger.warning("Review cycle cap %d < 0; clamping to 0.", value)
            return 0
        if value > 5:
            logger.warning("Review cycle cap %d > 5; clamping to 5.", value)
            return 5
        return value

    def _resolve_dump_llm_calls(cfg: dict[str, Any]) -> bool:
        """Resolve the universal LLM-call dump flag with legacy alias.

        Honors ``debug.dump_llm_calls`` (current name). When that key is
        absent but the legacy ``debug.dump_repair_prompts`` is present and
        truthy, treats it as opt-in and emits a one-time deprecation log so
        operators know to migrate. Default: False (callers must opt in).
        """
        debug = cfg.get("debug", {}) or {}
        if "dump_llm_calls" in debug:
            return bool(debug.get("dump_llm_calls"))
        legacy = debug.get("dump_repair_prompts")
        if legacy:
            logger.warning(
                "[gateway] debug.dump_repair_prompts is deprecated; "
                "honouring it as debug.dump_llm_calls=true. Migrate by "
                "renaming the key in your config.json."
            )
            return True
        return False

    def _resolve_dump_max_files(cfg: dict[str, Any]) -> int:
        """Resolve ``debug.dump_max_files`` with a sane default and clamp."""
        debug = cfg.get("debug", {}) or {}
        raw = debug.get("dump_max_files", 5000)
        try:
            value = int(raw)
        except (TypeError, ValueError):
            return 5000
        if value < 0:
            return 0
        # Soft ceiling — anything above 100k is almost certainly a typo.
        return min(value, 100000)

    def _clamp_judge_source(raw: Any) -> int:
        """Clamp ``node_throttle.judge_source_chars`` to [0, 200000]."""
        try:
            value = int(raw)
        except (TypeError, ValueError):
            return 16000
        return max(0, min(value, 200000))

    def _clamp_thinking_after(raw: Any) -> int:
        """Clamp ``node_throttle.repair_thinking_after_rounds`` to [0, 10]."""
        try:
            value = int(raw)
        except (TypeError, ValueError):
            return 2
        return max(0, min(value, 10))

    def _clamp_repair_iterations(raw: Any) -> int:
        """Clamp ``node_throttle.max_patch_repair_iterations`` to [1, 10].

        1 is the floor: the operator wants a single repair attempt before
        HITL — anything less would mean "no repair loop at all," which
        defeats the point of the node. 10 is the ceiling: past that the
        graph is just burning budget on hopeless retries.
        """
        try:
            value = int(raw)
        except (TypeError, ValueError):
            return 3
        if value < 1:
            logger.warning(
                "max_patch_repair_iterations %d < 1; clamping to 1 (single attempt).",
                value,
            )
            return 1
        if value > 10:
            logger.warning(
                "max_patch_repair_iterations %d > 10; clamping to 10.",
                value,
            )
            return 10
        return value

    def _clamp_distraction_rounds(raw: Any) -> int:
        """Clamp ``node_throttle.max_consecutive_distraction_rounds`` to [1, 10].

        1 is the floor: at minimum, the operator wants the harness to
        escalate after a single DISTRACTION verdict (effectively
        trusting the judgment LLM). 10 is the ceiling: past that, the
        counter never trips before the existing ``max_patch_repair_iterations``
        ceiling fires, defeating its purpose.
        """
        try:
            value = int(raw)
        except (TypeError, ValueError):
            return 3
        if value < 1:
            logger.warning(
                "max_consecutive_distraction_rounds %d < 1; clamping to 1.",
                value,
            )
            return 1
        if value > 10:
            logger.warning(
                "max_consecutive_distraction_rounds %d > 10; clamping to 10.",
                value,
            )
            return 10
        return value

    def _clamp_low_signal_rounds(raw: Any) -> int:
        """Clamp ``node_throttle.max_consecutive_low_signal_rounds`` to [1, 20].

        Ciod session 54f4eaf2 hit 21 consecutive low-signal PROGRESS
        verdicts before external kill; a default cap of 5 is chosen to
        catch the same pattern early while allowing brief bursts (bare
        AssertionError from pytest recovering after one round of judge
        confusion). Floor of 1 lets operators force immediate HITL on
        any low-signal verdict; ceiling of 20 keeps the gate meaningful
        even for permissive configs.
        """
        try:
            value = int(raw)
        except (TypeError, ValueError):
            return 5
        if value < 1:
            logger.warning(
                "max_consecutive_low_signal_rounds %d < 1; clamping to 1.",
                value,
            )
            return 1
        if value > 20:
            logger.warning(
                "max_consecutive_low_signal_rounds %d > 20; clamping to 20.",
                value,
            )
            return 20
        return value

    def _clamp_patcher_blocked_rounds(raw: Any) -> int:
        """Clamp ``node_throttle.max_consecutive_patcher_blocked_rounds``.

        Range [1, 20]. A patcher-blocked round changed zero bytes because
        the patcher refused the patch, not because the repair LLM chose
        wrongly, so it is held out of the distraction circuit breaker --
        but only for this many consecutive rounds, after which normal
        escalation resumes so an unpatchable file cannot spin forever.
        Floor of 1 keeps one round of grace (enough for the shared
        patch_feedback directive to reach the model and land a corrected
        anchor); ceiling of 20 keeps the bound meaningful.
        """
        try:
            value = int(raw)
        except (TypeError, ValueError):
            return 3
        if value < 1:
            logger.warning(
                "max_consecutive_patcher_blocked_rounds %d < 1; "
                "clamping to 1.",
                value,
            )
            return 1
        if value > 20:
            logger.warning(
                "max_consecutive_patcher_blocked_rounds %d > 20; "
                "clamping to 20.",
                value,
            )
            return 20
        return value

    def _clamp_hard_cap_multiplier(raw: Any) -> int:
        """Clamp ``node_throttle.total_hard_cap_multiplier`` to [1, 20].

        Floor 1: hard cap equals primary limit — no ceiling headroom,
        useful for operators who want the loop to escalate immediately
        after ``max_patch_repair_iterations`` rounds. Ceiling 20: caps
        the runaway risk when the primary limit is also large (a
        max_iterations=10 with multiplier=20 already lets the loop run
        200 rounds).
        """
        try:
            value = int(raw)
        except (TypeError, ValueError):
            return 4
        if value < 1:
            logger.warning(
                "total_hard_cap_multiplier %d < 1; clamping to 1.", value,
            )
            return 1
        if value > 20:
            logger.warning(
                "total_hard_cap_multiplier %d > 20; clamping to 20.", value,
            )
            return 20
        return value

    def _clamp_positive_int(
        raw: Any, *, name: str, default: int,
        floor: int = 1, ceiling: int = 100,
    ) -> int:
        """Generic int clamp for the router-tripwire / fanout knobs.
        Returns ``default`` on unparseable input, clamps to
        ``[floor, ceiling]`` on out-of-range values with a warning.

        Shared by the 2026-07-06 config promotions
        (``stuck_target_limit``, ``generic_no_progress_limit``,
        ``same_missing_dep_limit``, ``hard_security_ceiling_multiplier``,
        ``fanout.max_concurrency``) so every new knob gets identical
        guardrails without another bespoke clamp function per key.
        """
        try:
            value = int(raw)
        except (TypeError, ValueError):
            return default
        if value < floor:
            logger.warning(
                "%s %d < %d; clamping to %d.", name, value, floor, floor,
            )
            return floor
        if value > ceiling:
            logger.warning(
                "%s %d > %d; clamping to %d.", name, value, ceiling, ceiling,
            )
            return ceiling
        return value

    def _clamp_positive_float(
        raw: Any, *, name: str, default: float,
        floor: float = 1.0, ceiling: float = 3600.0,
    ) -> float:
        """Float variant of :func:`_clamp_positive_int` for
        ``fanout.timeout_seconds`` (any config knob measured in
        seconds). Ceiling default 3600s = 1h guards against typos that
        would effectively disable the per-task cancellation gate."""
        try:
            value = float(raw)
        except (TypeError, ValueError):
            return default
        if value < floor:
            logger.warning(
                "%s %s < %s; clamping to %s.", name, value, floor, floor,
            )
            return floor
        if value > ceiling:
            logger.warning(
                "%s %s > %s; clamping to %s.", name, value, ceiling, ceiling,
            )
            return ceiling
        return value

    def _clamp_discovery_iterations(raw: Any) -> int:
        try:
            value = int(raw)
        except (TypeError, ValueError):
            return 10
        if value < 1:
            logger.warning(
                "max_discovery_iterations %d < 1; clamping to 1 (one pass only).",
                value,
            )
            return 1
        if value > 30:
            logger.warning(
                "max_discovery_iterations %d > 30; clamping to 30.", value,
            )
            return 30
        return value

    def _resolve_max_tokens(raw: Any) -> Optional[int]:
        """Resolve an llm_dispatch.max_tokens_* value.

        Returns ``None`` (meaning "no limit") for blank inputs:
        missing key (None), empty string, or zero. validate_config_strict
        already rejects garbage strings / wrong types when the config
        comes from a config.json file, so the type-coercion branch here
        is the second line of defense for programmatic callers that
        hand-build a config dict (tests, embed-in-pipeline use cases).

        Provided positive ints are clamped to [256, 32768] for defense
        in depth.
        """
        if raw is None or raw == "" or raw == 0:
            return None
        try:
            value = int(raw)
        except (TypeError, ValueError):
            return None
        if value <= 0:
            return None
        if value < 256:
            logger.warning("max_tokens %d < 256; clamping to 256.", value)
            return 256
        if value > 32768:
            logger.warning("max_tokens %d > 32768; clamping to 32768.", value)
            return 32768
        return value

    llm_dispatch = config_dict.get("llm_dispatch", {}) or {}
    max_tokens_default = _resolve_max_tokens(
        llm_dispatch.get("max_tokens_default")
    )
    raw_per_role = llm_dispatch.get("max_tokens_per_role", {}) or {}
    max_tokens_per_role: dict[str, Optional[int]] = {}
    if isinstance(raw_per_role, dict):
        for role_name, role_mt in raw_per_role.items():
            if not isinstance(role_name, str) or not role_name.strip():
                continue
            max_tokens_per_role[role_name] = _resolve_max_tokens(role_mt)

    # Resolve per-variant thinking modes. The legacy ``<role>_mode`` key
    # supplies the primary's mode AND — when ``<role>_fallback_mode`` is
    # unset — the fallback's mode, preserving the old "one knob applies
    # to both" semantics. The new explicit fallback-mode key lets the
    # operator diverge the two paths from the configure page.
    def _mode(role: str, primary_default: str) -> str:
        return str(model_routing.get(f"{role}_mode", primary_default) or primary_default)

    def _fallback_mode(role: str, primary_default: str) -> str:
        explicit = str(model_routing.get(f"{role}_fallback_mode", "") or "")
        return explicit if explicit else _mode(role, primary_default)

    gateway_config = GatewayConfig(
        planning_primary=model_routing.get("planning_primary", ""),
        planning_mode=_mode("planning", "thinking_max"),
        planning_fallback=model_routing.get("planning_fallback", ""),
        planning_fallback_mode=_fallback_mode("planning", "thinking_max"),
        patching_primary=model_routing.get("patching_primary", ""),
        patching_mode=_mode("patching", "non_thinking"),
        patching_fallback=model_routing.get("patching_fallback", ""),
        patching_fallback_mode=_fallback_mode("patching", "non_thinking"),
        repair_primary=model_routing.get("repair_primary", ""),
        repair_fallback=model_routing.get("repair_fallback", ""),
        repair_mode=_mode("repair", "thinking"),
        repair_fallback_mode=_fallback_mode("repair", "thinking"),
        doc_reviewer_primary=model_routing.get("doc_reviewer_primary", ""),
        doc_reviewer_mode=_mode("doc_reviewer", "thinking"),
        doc_reviewer_fallback=model_routing.get("doc_reviewer_fallback", ""),
        doc_reviewer_fallback_mode=_fallback_mode("doc_reviewer", "thinking"),
        max_doc_review_cycles=_clamp_cycles(node_throttle.get("max_doc_review_cycles", 1), 1),
        code_reviewer_primary=model_routing.get("code_reviewer_primary", ""),
        code_reviewer_mode=_mode("code_reviewer", "thinking"),
        code_reviewer_fallback=model_routing.get("code_reviewer_fallback", ""),
        code_reviewer_fallback_mode=_fallback_mode("code_reviewer", "thinking"),
        max_code_review_cycles=_clamp_cycles(node_throttle.get("max_code_review_cycles", 1), 1),
        # Requirement gap-fill (P2). decomposition_primary defaults to
        # planning_primary so it always resolves without extra config.
        decomposition_primary=(
            model_routing.get("decomposition_primary", "")
            or model_routing.get("planning_primary", "")
        ),
        decomposition_mode=_mode("decomposition", _mode("planning", "thinking_max")),
        decomposition_fallback=model_routing.get("decomposition_fallback", ""),
        decomposition_fallback_mode=_fallback_mode("decomposition", "thinking"),
        decomposition_reviewer_primary=model_routing.get("decomposition_reviewer_primary", ""),
        decomposition_reviewer_mode=_mode("decomposition_reviewer", "non_thinking"),
        decomposition_reviewer_fallback=model_routing.get("decomposition_reviewer_fallback", ""),
        decomposition_reviewer_fallback_mode=_fallback_mode("decomposition_reviewer", "non_thinking"),
        max_requirement_gap_fill_cycles=max(1, min(5, int(
            node_throttle.get("max_requirement_gap_fill_cycles", 2) or 2
        ))),
        max_discovery_iterations=_clamp_discovery_iterations(
            node_throttle.get("max_discovery_iterations", 10)
        ),
        max_patch_repair_iterations=_clamp_repair_iterations(
            node_throttle.get("max_patch_repair_iterations", 5)
        ),
        judge_source_chars=_clamp_judge_source(
            node_throttle.get("judge_source_chars", 16000)
        ),
        repair_thinking_after_rounds=_clamp_thinking_after(
            node_throttle.get("repair_thinking_after_rounds", 2)
        ),
        max_consecutive_distraction_rounds=_clamp_distraction_rounds(
            node_throttle.get("max_consecutive_distraction_rounds", 3)
        ),
        max_consecutive_low_signal_rounds=_clamp_low_signal_rounds(
            node_throttle.get("max_consecutive_low_signal_rounds", 5)
        ),
        max_consecutive_patcher_blocked_rounds=(
            _clamp_patcher_blocked_rounds(
                node_throttle.get("max_consecutive_patcher_blocked_rounds", 3)
            )
        ),
        max_related_evidence_files=_clamp_positive_int(
            node_throttle.get("max_related_evidence_files", 6),
            name="node_throttle.max_related_evidence_files",
            default=6, floor=1, ceiling=24,
        ),
        preflight_section_char_cap=_clamp_positive_int(
            node_throttle.get("preflight_section_char_cap", 48000),
            name="node_throttle.preflight_section_char_cap",
            default=48000, floor=4000, ceiling=400000,
        ),
        spec_review_product_spec_chars=_clamp_positive_int(
            node_throttle.get(
                "spec_review_product_spec_chars",
                DEFAULT_SPEC_REVIEW_PRODUCT_SPEC_CHARS,
            ),
            name="node_throttle.spec_review_product_spec_chars",
            default=DEFAULT_SPEC_REVIEW_PRODUCT_SPEC_CHARS,
            floor=1000, ceiling=400000,
        ),
        spec_review_requirements_chars=_clamp_positive_int(
            node_throttle.get(
                "spec_review_requirements_chars",
                DEFAULT_SPEC_REVIEW_REQUIREMENTS_CHARS,
            ),
            name="node_throttle.spec_review_requirements_chars",
            default=DEFAULT_SPEC_REVIEW_REQUIREMENTS_CHARS,
            floor=4000, ceiling=400000,
        ),
        spec_revise_min_size_ratio=_clamp_positive_float(
            node_throttle.get(
                "spec_revise_min_size_ratio", DEFAULT_SPEC_REVISE_MIN_SIZE_RATIO,
            ),
            name="node_throttle.spec_revise_min_size_ratio",
            default=DEFAULT_SPEC_REVISE_MIN_SIZE_RATIO,
            floor=0.0, ceiling=1.0,
        ),
        spec_contract_rewrite_passes=_clamp_positive_int(
            node_throttle.get(
                "spec_contract_rewrite_passes", DEFAULT_SPEC_CONTRACT_REWRITE_PASSES,
            ),
            name="node_throttle.spec_contract_rewrite_passes",
            default=DEFAULT_SPEC_CONTRACT_REWRITE_PASSES,
            floor=0, ceiling=3,
        ),
        spec_layering_rewrite_passes=_clamp_positive_int(
            node_throttle.get(
                "spec_layering_rewrite_passes", DEFAULT_SPEC_LAYERING_REWRITE_PASSES,
            ),
            name="node_throttle.spec_layering_rewrite_passes",
            default=DEFAULT_SPEC_LAYERING_REWRITE_PASSES,
            floor=0, ceiling=3,
        ),
        spec_dropped_restore_passes=_clamp_positive_int(
            node_throttle.get(
                "spec_dropped_restore_passes", DEFAULT_SPEC_DROPPED_RESTORE_PASSES,
            ),
            name="node_throttle.spec_dropped_restore_passes",
            default=DEFAULT_SPEC_DROPPED_RESTORE_PASSES,
            floor=0, ceiling=3,
        ),
        layer_outline_chars=_clamp_positive_int(
            node_throttle.get("layer_outline_chars", DEFAULT_LAYER_OUTLINE_CHARS),
            name="node_throttle.layer_outline_chars",
            default=DEFAULT_LAYER_OUTLINE_CHARS,
            floor=0, ceiling=60000,
        ),
        spec_overlap_passes=_clamp_positive_int(
            node_throttle.get("spec_overlap_passes", DEFAULT_SPEC_OVERLAP_PASSES),
            name="node_throttle.spec_overlap_passes",
            default=DEFAULT_SPEC_OVERLAP_PASSES,
            floor=0, ceiling=3,
        ),
        spec_overlap_similarity_percent=_clamp_positive_int(
            node_throttle.get(
                "spec_overlap_similarity_percent",
                DEFAULT_SPEC_OVERLAP_SIMILARITY_PERCENT,
            ),
            name="node_throttle.spec_overlap_similarity_percent",
            default=DEFAULT_SPEC_OVERLAP_SIMILARITY_PERCENT,
            floor=0, ceiling=100,
        ),
        diff_approval_required=bool(
            (config_dict.get("security", {}) or {}).get("diff_approval_required", False)),
        spec_questions_per_call=_clamp_positive_int(
            node_throttle.get("spec_questions_per_call", DEFAULT_SPEC_QUESTIONS_PER_CALL),
            name="node_throttle.spec_questions_per_call",
            default=DEFAULT_SPEC_QUESTIONS_PER_CALL,
            floor=0, ceiling=60,
        ),
        spec_questions_surroundings_chars=_clamp_positive_int(
            node_throttle.get(
                "spec_questions_surroundings_chars",
                DEFAULT_SPEC_QUESTIONS_SURROUNDINGS_CHARS,
            ),
            name="node_throttle.spec_questions_surroundings_chars",
            default=DEFAULT_SPEC_QUESTIONS_SURROUNDINGS_CHARS,
            floor=0, ceiling=100000,
        ),
        architecture_stack_fix_attempts=_clamp_positive_int(
            node_throttle.get(
                "architecture_stack_fix_attempts",
                DEFAULT_ARCHITECTURE_STACK_FIX_ATTEMPTS,
            ),
            name="node_throttle.architecture_stack_fix_attempts",
            default=DEFAULT_ARCHITECTURE_STACK_FIX_ATTEMPTS,
            floor=0, ceiling=5,
        ),
        total_hard_cap_multiplier=_clamp_hard_cap_multiplier(
            node_throttle.get("total_hard_cap_multiplier", 4)
        ),
        # Phase G + Phase J — end-of-session repair / regression knobs.
        # Clamp the cycle / cap fields to sane ranges so a bogus
        # operator value (e.g. cycles=0 or cap=999999) doesn't silently
        # disable the gate or blow up prompt sizes.
        max_end_of_session_regression_cycles=max(1, min(10, int(
            node_throttle.get("max_end_of_session_regression_cycles", 3) or 3
        ))),
        end_of_session_repair_diagnostic_cap=max(1, min(200, int(
            node_throttle.get(
                "end_of_session_repair_diagnostic_cap", 30,
            ) or 30
        ))),
        end_of_session_repair_inventory_cap=max(1, min(1000, int(
            node_throttle.get(
                "end_of_session_repair_inventory_cap", 150,
            ) or 150
        ))),
        end_of_session_force_reasoning_model=bool(node_throttle.get(
            "end_of_session_force_reasoning_model", True,
        )),
        stuck_target_limit=_clamp_positive_int(
            node_throttle.get("stuck_target_limit", 3),
            name="stuck_target_limit", default=3, floor=1, ceiling=50,
        ),
        generic_no_progress_limit=_clamp_positive_int(
            node_throttle.get("generic_no_progress_limit", 5),
            name="generic_no_progress_limit", default=5, floor=1, ceiling=50,
        ),
        same_missing_dep_limit=_clamp_positive_int(
            node_throttle.get("same_missing_dep_limit", 3),
            name="same_missing_dep_limit", default=3, floor=1, ceiling=50,
        ),
        hard_security_ceiling_multiplier=_clamp_positive_int(
            (config_dict.get("security", {}) or {}).get(
                "hard_ceiling_multiplier", 3,
            ),
            name="hard_ceiling_multiplier", default=3, floor=1, ceiling=20,
        ),
        fanout_max_concurrency=_clamp_positive_int(
            (config_dict.get("fanout", {}) or {}).get(
                "max_concurrency", 8,
            ),
            name="fanout.max_concurrency", default=8, floor=1, ceiling=64,
        ),
        fanout_timeout_seconds=_clamp_positive_float(
            (config_dict.get("fanout", {}) or {}).get(
                "timeout_seconds", 180.0,
            ),
            name="fanout.timeout_seconds", default=180.0,
            floor=1.0, ceiling=3600.0,
        ),
        ollama_local_model=model_routing.get("ollama_local_model", ""),
        ollama_local_backup=model_routing.get("ollama_local_backup", ""),
        force_local_only=model_routing.get("force_local_only", False),
        hard_cap_usd=resolve_hard_cap_usd(token_budget),
        default_hard_cap_usd=_clamp_positive_float(
            token_budget.get("default_hard_cap_usd", DEFAULT_HARD_CAP_USD),
            name="token_budget.default_hard_cap_usd",
            default=DEFAULT_HARD_CAP_USD, floor=0.01, ceiling=100000.0,
        ),
        synthesis_envelope_usd=_clamp_positive_float(
            token_budget.get("synthesis_envelope_usd", DEFAULT_SYNTHESIS_ENVELOPE_USD),
            name="token_budget.synthesis_envelope_usd",
            default=DEFAULT_SYNTHESIS_ENVELOPE_USD, floor=0.01, ceiling=100000.0,
        ),
        installation_doc_floor_usd=_clamp_positive_float(
            token_budget.get("installation_doc_floor_usd", DEFAULT_INSTALLATION_DOC_FLOOR_USD),
            name="token_budget.installation_doc_floor_usd",
            default=DEFAULT_INSTALLATION_DOC_FLOOR_USD, floor=0.01, ceiling=100000.0,
        ),
        fanout_default_budget_usd=_clamp_positive_float(
            token_budget.get("fanout_default_budget_usd", DEFAULT_FANOUT_BUDGET_USD),
            name="token_budget.fanout_default_budget_usd",
            default=DEFAULT_FANOUT_BUDGET_USD, floor=0.01, ceiling=100000.0,
        ),
        force_local_below_usd=_clamp_positive_float(
            (token_budget.get("gates", {}) or {}).get(
                "force_local_below_usd", DEFAULT_FORCE_LOCAL_BELOW_USD),
            name="token_budget.gates.force_local_below_usd",
            default=DEFAULT_FORCE_LOCAL_BELOW_USD, floor=0.0, ceiling=100000.0,
        ),
        refuse_if_est_cost_fraction_over=_clamp_positive_float(
            (token_budget.get("gates", {}) or {}).get(
                "refuse_if_est_cost_fraction_over", DEFAULT_REFUSE_EST_COST_FRACTION),
            name="token_budget.gates.refuse_if_est_cost_fraction_over",
            default=DEFAULT_REFUSE_EST_COST_FRACTION, floor=0.0, ceiling=1.0,
        ),
        low_budget_skip_usd=_clamp_positive_float(
            (token_budget.get("gates", {}) or {}).get(
                "low_budget_skip_usd", DEFAULT_LOW_BUDGET_SKIP_USD),
            name="token_budget.gates.low_budget_skip_usd",
            default=DEFAULT_LOW_BUDGET_SKIP_USD, floor=0.0, ceiling=100000.0,
        ),
        min_call_budget_usd=_clamp_positive_float(
            (token_budget.get("gates", {}) or {}).get(
                "min_call_budget_usd", DEFAULT_MIN_CALL_BUDGET_USD),
            name="token_budget.gates.min_call_budget_usd",
            default=DEFAULT_MIN_CALL_BUDGET_USD, floor=0.0, ceiling=100000.0,
        ),
        retry_charge={
            "enabled": bool(
                (token_budget.get("retry_charge", {}) or {}).get(
                    "enabled", DEFAULT_RETRY_CHARGE_ENABLED)
            ),
            "charge_read_timeouts": bool(
                (token_budget.get("retry_charge", {}) or {}).get(
                    "charge_read_timeouts", DEFAULT_RETRY_CHARGE_READ_TIMEOUTS)
            ),
            "charge_server_errors": bool(
                (token_budget.get("retry_charge", {}) or {}).get(
                    "charge_server_errors", DEFAULT_RETRY_CHARGE_SERVER_ERRORS)
            ),
            "fallback_output_tokens": _clamp_positive_int(
                (token_budget.get("retry_charge", {}) or {}).get(
                    "fallback_output_tokens",
                    DEFAULT_RETRY_CHARGE_FALLBACK_OUTPUT_TOKENS),
                name="token_budget.retry_charge.fallback_output_tokens",
                default=DEFAULT_RETRY_CHARGE_FALLBACK_OUTPUT_TOKENS,
                floor=0, ceiling=1_000_000,
            ),
        },
        # Provider retry / backoff resilience (llm_dispatch).
        max_retries=_clamp_positive_int(
            llm_dispatch.get("max_retries", DEFAULT_MAX_RETRIES),
            name="llm_dispatch.max_retries", default=DEFAULT_MAX_RETRIES,
            floor=0, ceiling=50,
        ),
        base_delay=_clamp_positive_float(
            llm_dispatch.get("retry_base_delay_seconds", DEFAULT_RETRY_BASE_DELAY_SECONDS),
            name="llm_dispatch.retry_base_delay_seconds",
            default=DEFAULT_RETRY_BASE_DELAY_SECONDS, floor=0.0, ceiling=600.0,
        ),
        retry_max_delay_seconds=_clamp_positive_float(
            llm_dispatch.get("retry_max_delay_seconds", DEFAULT_RETRY_MAX_DELAY_SECONDS),
            name="llm_dispatch.retry_max_delay_seconds",
            default=DEFAULT_RETRY_MAX_DELAY_SECONDS, floor=0.0, ceiling=3600.0,
        ),
        retry_max_total_seconds=_clamp_positive_float(
            llm_dispatch.get("retry_max_total_seconds", DEFAULT_RETRY_MAX_TOTAL_SECONDS),
            name="llm_dispatch.retry_max_total_seconds",
            default=DEFAULT_RETRY_MAX_TOTAL_SECONDS, floor=1.0, ceiling=86400.0,
        ),
        empty_content_retries=_clamp_positive_int(
            llm_dispatch.get("empty_content_retries", DEFAULT_EMPTY_CONTENT_RETRIES),
            name="llm_dispatch.empty_content_retries",
            default=DEFAULT_EMPTY_CONTENT_RETRIES, floor=0, ceiling=20,
        ),
        empty_truncation_suppress_retries=_clamp_positive_int(
            llm_dispatch.get(
                "empty_truncation_suppress_retries",
                DEFAULT_EMPTY_TRUNCATION_SUPPRESS_RETRIES,
            ),
            name="llm_dispatch.empty_truncation_suppress_retries",
            default=DEFAULT_EMPTY_TRUNCATION_SUPPRESS_RETRIES,
            floor=0, ceiling=5,
        ),
        request_timeout_seconds=_clamp_positive_float(
            llm_dispatch.get("request_timeout_seconds", DEFAULT_REQUEST_TIMEOUT_SECONDS),
            name="llm_dispatch.request_timeout_seconds",
            default=DEFAULT_REQUEST_TIMEOUT_SECONDS, floor=1.0, ceiling=86400.0,
        ),
        connect_timeout_seconds=_clamp_positive_float(
            llm_dispatch.get("connect_timeout_seconds", DEFAULT_CONNECT_TIMEOUT_SECONDS),
            name="llm_dispatch.connect_timeout_seconds",
            default=DEFAULT_CONNECT_TIMEOUT_SECONDS, floor=1.0, ceiling=3600.0,
        ),
        request_timeout_per_role={
            str(k): float(v)
            for k, v in (llm_dispatch.get("request_timeout_per_role") or {}).items()
            if isinstance(v, (int, float)) and float(v) > 0
        },
        total_request_timeout_seconds=_clamp_positive_float(
            llm_dispatch.get(
                "total_request_timeout_seconds",
                DEFAULT_TOTAL_REQUEST_TIMEOUT_SECONDS,
            ),
            name="llm_dispatch.total_request_timeout_seconds",
            default=DEFAULT_TOTAL_REQUEST_TIMEOUT_SECONDS,
            floor=1.0, ceiling=86400.0,
        ),
        total_request_timeout_per_role={
            str(k): float(v)
            for k, v in (
                llm_dispatch.get("total_request_timeout_per_role") or {}
            ).items()
            if isinstance(v, (int, float)) and float(v) > 0
        },
        # floor=0.0 on all three: 0 is the documented "off" value, so clamping
        # it up to 1.0 would silently re-enable a watchdog an operator turned
        # off (and, at 1s, make it dump constantly).
        stall_watchdog_seconds=_clamp_positive_float(
            llm_dispatch.get(
                "stall_watchdog_seconds", DEFAULT_STALL_WATCHDOG_SECONDS,
            ),
            name="llm_dispatch.stall_watchdog_seconds",
            default=DEFAULT_STALL_WATCHDOG_SECONDS,
            floor=0.0, ceiling=86400.0,
        ),
        stall_watchdog_seconds_per_role=_stall_watchdog_per_role(
            llm_dispatch.get("stall_watchdog_seconds_per_role"),
        ),
        stall_watchdog_repeat_seconds=_clamp_positive_float(
            llm_dispatch.get(
                "stall_watchdog_repeat_seconds",
                DEFAULT_STALL_WATCHDOG_REPEAT_SECONDS,
            ),
            name="llm_dispatch.stall_watchdog_repeat_seconds",
            default=DEFAULT_STALL_WATCHDOG_REPEAT_SECONDS,
            floor=0.0, ceiling=86400.0,
        ),
        stall_watchdog_hard_seconds=_clamp_positive_float(
            llm_dispatch.get(
                "stall_watchdog_hard_seconds",
                DEFAULT_STALL_WATCHDOG_HARD_SECONDS,
            ),
            name="llm_dispatch.stall_watchdog_hard_seconds",
            default=DEFAULT_STALL_WATCHDOG_HARD_SECONDS,
            floor=0.0, ceiling=86400.0,
        ),
        retry_network_cooloff_seconds=_clamp_positive_float(
            llm_dispatch.get("retry_network_cooloff_seconds", DEFAULT_RETRY_NETWORK_COOLOFF_SECONDS),
            name="llm_dispatch.retry_network_cooloff_seconds",
            default=DEFAULT_RETRY_NETWORK_COOLOFF_SECONDS, floor=0.0, ceiling=3600.0,
        ),
        network_cooloff_attempts=_clamp_positive_int(
            llm_dispatch.get("network_cooloff_attempts", DEFAULT_NETWORK_COOLOFF_ATTEMPTS),
            name="llm_dispatch.network_cooloff_attempts",
            default=DEFAULT_NETWORK_COOLOFF_ATTEMPTS, floor=0, ceiling=10,
        ),
        fallback_on_timeout=bool(
            llm_dispatch.get("fallback_on_timeout", True)
        ),
        stages={
            str(k): float(v)
            for k, v in (token_budget.get("stages") or {}).items()
            if isinstance(v, (int, float))
        },
        dump_llm_calls=_resolve_dump_llm_calls(config_dict),
        dump_max_files=_resolve_dump_max_files(config_dict),
        measure_spec_usage=bool(
            (config_dict.get("debug") or {}).get("measure_spec_usage", False)
        ),
        scoped_spec_context=bool(
            (config_dict.get("planning") or {}).get(
                "scoped_spec_context", False)
        ),
        enforce_read_before_edit=bool(
            (config_dict.get("patcher", {}) or {}).get(
                "enforce_read_before_edit", True,
            )
        ),
        use_structured_tools=bool(
            (config_dict.get("patcher", {}) or {}).get(
                "use_structured_tools", True,
            )
        ),
        context_window_threshold_pct=token_budget.get("context_window_threshold_pct", 0.85),
        ssl_verify=config_dict.get("ssl_verify", True),
        max_tokens_default=max_tokens_default,
        max_tokens_per_role=max_tokens_per_role,
        prompt_cache_enabled=bool(
            llm_dispatch.get("prompt_cache_enabled", True)
        ),
        llm_judgment_hitl_escalation_summary=bool(
            (config_dict.get("llm_judgment", {}) or {}).get(
                "hitl_escalation_summary", True,
            )
        ),
        llm_judgment_patcher_rejection_diagnosis=bool(
            (config_dict.get("llm_judgment", {}) or {}).get(
                "patcher_rejection_diagnosis", True,
            )
        ),
        llm_judgment_preflight_autofix=bool(
            (config_dict.get("llm_judgment", {}) or {}).get(
                "preflight_autofix_judgment", True,
            )
        ),
        llm_judgment_discovery_saturation=bool(
            (config_dict.get("llm_judgment", {}) or {}).get(
                "discovery_saturation_check", True,
            )
        ),
        llm_judgment_repair_reflection=bool(
            (config_dict.get("llm_judgment", {}) or {}).get(
                "repair_reflection", True,
            )
        ),
        llm_judgment_repair_history_condense=bool(
            (config_dict.get("llm_judgment", {}) or {}).get(
                "repair_history_condense", True,
            )
        ),
        repair_structured_diagnostic_payload=bool(
            (config_dict.get("repair", {}) or {}).get(
                "structured_diagnostic_payload", True,
            )
        ),
        repair_guarded_test_window_head_lines=_clamp_positive_int(
            (config_dict.get("repair", {}) or {}).get(
                "guarded_test_window_head_lines", 40,
            ),
            name="repair.guarded_test_window_head_lines",
            default=40, floor=0, ceiling=500,
        ),
        repair_guarded_test_window_radius=_clamp_positive_int(
            (config_dict.get("repair", {}) or {}).get(
                "guarded_test_window_radius", 25,
            ),
            name="repair.guarded_test_window_radius",
            default=25, floor=0, ceiling=500,
        ),
        repair_test_edit_max_files_per_round=_clamp_positive_int(
            (config_dict.get("repair", {}) or {}).get(
                "test_edit_max_files_per_round", 3,
            ),
            name="repair.test_edit_max_files_per_round",
            default=3, floor=1, ceiling=50,
        ),
        repair_test_edit_max_diff_chars=_clamp_positive_int(
            (config_dict.get("repair", {}) or {}).get(
                "test_edit_max_diff_chars", 12000,
            ),
            name="repair.test_edit_max_diff_chars",
            default=12000, floor=1000, ceiling=200000,
        ),
        repair_test_edit_max_report_chars=_clamp_positive_int(
            (config_dict.get("repair", {}) or {}).get(
                "test_edit_max_report_chars", 2000,
            ),
            name="repair.test_edit_max_report_chars",
            default=2000, floor=0, ceiling=20000,
        ),
        repair_run_tests_tool=bool(
            (config_dict.get("repair", {}) or {}).get("run_tests_tool", True)
        ),
        repair_run_tests_max_per_round=_clamp_positive_int(
            (config_dict.get("repair", {}) or {}).get(
                "run_tests_max_per_round", 4,
            ),
            name="repair.run_tests_max_per_round",
            default=4, floor=0, ceiling=20,
        ),
        repair_run_tests_max_selectors=_clamp_positive_int(
            (config_dict.get("repair", {}) or {}).get(
                "run_tests_max_selectors", 10,
            ),
            name="repair.run_tests_max_selectors",
            default=10, floor=1, ceiling=50,
        ),
        repair_run_tests_timeout_seconds=_clamp_positive_int(
            (config_dict.get("repair", {}) or {}).get(
                "run_tests_timeout_seconds", 120,
            ),
            name="repair.run_tests_timeout_seconds",
            default=120, floor=10, ceiling=1800,
        ),
        repair_run_tests_max_output_chars=_clamp_positive_int(
            (config_dict.get("repair", {}) or {}).get(
                "run_tests_max_output_chars", 6000,
            ),
            name="repair.run_tests_max_output_chars",
            default=6000, floor=500, ceiling=40000,
        ),
        repair_run_tests_trial_edits=bool(
            (config_dict.get("repair", {}) or {}).get(
                "run_tests_trial_edits", True,
            )
        ),
        repair_run_tests_accept_passing_trial=bool(
            (config_dict.get("repair", {}) or {}).get(
                "run_tests_accept_passing_trial", True,
            )
        ),
        llm_judgment_discovery_followup_focus=bool(
            (config_dict.get("llm_judgment", {}) or {}).get(
                "discovery_followup_focus", True,
            )
        ),
        llm_judgment_app_usage_guide=bool(
            (config_dict.get("llm_judgment", {}) or {}).get(
                "app_usage_guide", True,
            )
        ),
    )
    return Gateway(gateway_config)
