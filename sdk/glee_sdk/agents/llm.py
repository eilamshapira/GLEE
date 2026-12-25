"""LiteLLM-backed language model player with reasoning controls and telemetry."""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Any, Callable

from glee_sdk.agents.base import BaseAgent
from glee_sdk.agents.heuristic import (
    cap_outgoing_message,
    heuristic_action,
    sanitize_state_for_prompt,
)
from glee_sdk.registry import get_engine
from glee_sdk.types import SeatInfo

logger = logging.getLogger("glee_sdk.llm")

DEFAULT_SYSTEM_PROMPT = """\
You are a strategic player in an economic game. You will be shown the game's
rules and situation, the state visible to you, and the required action format.

Play to maximize YOUR OWN payoff.

Reply with ONLY a JSON object for your chosen action — no explanation, no
markdown fences, and no text before or after the JSON.
"""

_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_SECRET_RE = re.compile(
    r"(sk-[A-Za-z0-9_\-]{6,}|AIza[A-Za-z0-9_\-]{6,}|Bearer\s+[^\s\"']+|api[_-]?key\s*[=:]\s*[^\s,\"']+)",
    re.IGNORECASE,
)
_FATAL_EXC_NAMES = frozenset(
    {
        "AuthenticationError",
        "PermissionDeniedError",
        "NotFoundError",
        "BudgetExceededError",
        "UnsupportedParamsError",
    }
)


def _scrub_error_text(msg: Any) -> str:
    return _SECRET_RE.sub("[REDACTED]", str(msg))


def _is_non_retryable_provider_error(exc: Exception) -> bool:
    if type(exc).__name__ in _FATAL_EXC_NAMES:
        return True
    status = getattr(exc, "status_code", None)
    return status in (401, 403, 404)


def extract_json_and_thought(
    raw_text: str,
    *,
    preferred_keys: set[str] | None = None,
) -> tuple[dict[str, Any], str | None]:
    """Strip inline ``<think>`` blocks and markdown fences, returning ``(action_dict, inline_thought)``."""
    thoughts = [m.strip() for m in _THINK_BLOCK_RE.findall(raw_text) if m.strip()]
    cleaned = _THINK_BLOCK_RE.sub("", raw_text).strip()
    cleaned = _FENCE_RE.sub("", cleaned).strip()
    inline_thought = "\n\n".join(thoughts) if thoughts else None

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed, inline_thought
    except json.JSONDecodeError:
        pass

    # Balanced JSON object scan (handles multiple objects in prose without greedy merging):
    decoder = json.JSONDecoder()
    candidates: list[dict[str, Any]] = []
    pos = 0
    while True:
        brace = cleaned.find("{", pos)
        if brace == -1:
            break
        try:
            obj, end = decoder.raw_decode(cleaned, brace)
            if isinstance(obj, dict):
                candidates.append(obj)
                pos = end
                continue
        except json.JSONDecodeError:
            pass
        pos = brace + 1

    if not candidates:
        raise ValueError("No JSON object found in model output")

    if preferred_keys:
        matching = [c for c in candidates if preferred_keys.intersection(c.keys())]
        if matching:
            return matching[-1], inline_thought
    return candidates[-1], inline_thought


class LLMPlayer(BaseAgent):
    """Configurable LLM player supporting reasoning budgets, retries, and full telemetry.

    Requires ``pip install "glee-sdk[llm]"`` (``litellm``).
    """

    kind: str = "llm"

    def __init__(
        self,
        model: str,
        *,
        agent_id: str | None = None,
        thinking_budget: int | None = None,
        reasoning_effort: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout: float = 60.0,
        max_retries: int = 2,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        sanitize_incoming: bool = True,
        fallback: str | Callable[[dict[str, Any]], dict[str, Any]] | None = "heuristic",
        is_anchor: bool = False,
        completion_fn: Callable[..., Any] | None = None,
        extra_kwargs: dict[str, Any] | None = None,
    ):
        resolved_id = agent_id or self._default_arm_id(model, thinking_budget, reasoning_effort)
        super().__init__(agent_id=resolved_id)
        if thinking_budget is not None:
            if thinking_budget < 0:
                raise ValueError("thinking_budget must be >= 0")
            model_lower = model.lower()
            if (
                thinking_budget > 0
                and ("anthropic" in model_lower or "claude" in model_lower)
                and thinking_budget < 1024
            ):
                raise ValueError(
                    "Anthropic/Claude models require thinking_budget >= 1024 when enabled (or 0 to disable)"
                )
        self.model = model
        self.thinking_budget = thinking_budget
        self.reasoning_effort = reasoning_effort
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.max_retries = max_retries
        self.system_prompt = system_prompt
        self.sanitize_incoming = sanitize_incoming
        self.fallback = fallback
        self.is_anchor = is_anchor
        self._completion_fn = completion_fn
        self.extra_kwargs = dict(extra_kwargs or {})

    @staticmethod
    def _default_arm_id(
        model: str,
        thinking_budget: int | None,
        reasoning_effort: str | None,
    ) -> str:
        short = model.split("/")[-1]
        if thinking_budget is not None:
            return f"{short}-t{thinking_budget}"
        if reasoning_effort is not None:
            return f"{short}-{reasoning_effort}"
        return short

    @property
    def provider(self) -> str | None:
        if "/" in self.model:
            return self.model.split("/", 1)[0]
        return None

    def seat_info(self, seat: str, role: str) -> SeatInfo:
        if self.thinking_budget is not None:
            r_mode = "budget_tokens"
        elif self.reasoning_effort is not None:
            r_mode = "effort_level"
        else:
            r_mode = "none"
        return SeatInfo(
            seat=seat,
            role=role,
            kind="llm",
            agent_id=self.agent_id,
            base_model=self.model.split("/")[-1],
            provider=self.provider,
            reasoning_mode=r_mode,
            reasoning_budget=self.thinking_budget,
            reasoning_effort=self.reasoning_effort,
            is_anchor=self.is_anchor,
        )

    def _get_completion_fn(self) -> Callable[..., Any]:
        if self._completion_fn is not None:
            return self._completion_fn
        try:
            from litellm import completion
        except ImportError as exc:
            raise ImportError(
                "LLMPlayer requires litellm. Install with: pip install 'glee-sdk[llm]'"
            ) from exc
        return completion

    def _build_user_content(self, game: dict[str, Any]) -> str | list[dict[str, Any]]:
        state = (
            sanitize_state_for_prompt(game["game_state"])
            if self.sanitize_incoming
            else game["game_state"]
        )
        text_body = (
            f"{game['prompt']}\n\n"
            f"Visible game state:\n{json.dumps(state, indent=2)}\n\n"
            f"Valid action schema:\n{json.dumps(game['valid_actions'], indent=2)}\n\n"
            f"Reply with ONLY the JSON action object."
        )
        if game.get("last_error"):
            err = game["last_error"]
            text_body += (
                f"\n\nWARNING: Your previous submission was rejected ({err.get('error')}). "
                f"Return a corrected valid JSON action."
            )

        extra_parts = game.get("content_parts")
        if not extra_parts:
            return text_body

        blocks: list[dict[str, Any]] = [{"type": "text", "text": text_body}]
        for part in extra_parts:
            if isinstance(part, dict):
                blocks.append(part)
        return blocks

    def _completion_kwargs(self) -> dict[str, Any]:
        kw: dict[str, Any] = {
            "model": self.model,
            "timeout": self.timeout,
            "drop_params": True,
            **self.extra_kwargs,
        }
        if self.temperature is not None:
            kw["temperature"] = self.temperature
        if self.max_tokens is not None:
            kw["max_tokens"] = self.max_tokens
        if self.thinking_budget is not None:
            if self.thinking_budget > 0:
                kw["thinking"] = {
                    "type": "enabled",
                    "budget_tokens": int(self.thinking_budget),
                }
            else:
                kw["thinking"] = {"type": "disabled"}
        if self.reasoning_effort is not None:
            kw["reasoning_effort"] = self.reasoning_effort
        return kw

    @staticmethod
    def _extract_usage_and_trace(
        response: Any,
        inline_thought: str | None,
    ) -> dict[str, Any]:
        msg = response.choices[0].message
        provider_trace = (
            getattr(msg, "reasoning_content", None)
            or getattr(msg, "reasoning", None)
            or inline_thought
        )
        thinking_blocks = getattr(msg, "thinking_blocks", None)
        if not provider_trace and isinstance(thinking_blocks, list):
            chunks = [
                b.get("thinking", "")
                for b in thinking_blocks
                if isinstance(b, dict) and b.get("thinking")
            ]
            if chunks:
                provider_trace = "\n\n".join(chunks)

        usage = getattr(response, "usage", None)
        in_tok = getattr(usage, "prompt_tokens", None) if usage else None
        out_tok = getattr(usage, "completion_tokens", None) if usage else None
        r_tok = None
        if usage is not None:
            details = getattr(usage, "completion_tokens_details", None)
            if details is not None:
                r_tok = getattr(details, "reasoning_tokens", None)
            if r_tok is None:
                r_tok = getattr(usage, "reasoning_tokens", None)

        cost: float | None = None
        try:
            from litellm import completion_cost

            c_val = completion_cost(completion_response=response)
            if c_val is not None:
                cost = float(c_val)
        except Exception:
            cost = None

        return {
            "reasoning_trace": str(provider_trace) if provider_trace else None,
            "input_tokens": int(in_tok) if in_tok is not None else None,
            "output_tokens": int(out_tok) if out_tok is not None else None,
            "reasoning_tokens": int(r_tok) if r_tok is not None else None,
            "cost_usd": cost,
        }

    def _validate_locally(self, game: dict[str, Any], action: dict[str, Any]) -> tuple[bool, str]:
        try:
            eng = get_engine(game["game_family"])
            # Construct a permissive validation state mirroring player view:
            st = dict(game["game_state"])
            st.setdefault("game_family", game["game_family"])
            st.setdefault("phase", game["phase"])
            st.setdefault("current_player", game["your_player"])
            if "max_rounds" not in st:
                st["max_rounds"] = 999_999
                st.setdefault("horizon_known", False)
            if hasattr(eng, "validate_move"):
                return eng.validate_move(st, game["your_player"], action)
        except Exception:
            pass
        return True, ""

    def act(self, game: dict[str, Any]) -> dict[str, Any]:
        comp_fn = self._get_completion_fn()
        user_content = self._build_user_content(game)
        prompt_str = user_content if isinstance(user_content, str) else game.get("prompt", "")
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_content},
        ]

        total_in = 0
        total_out = 0
        total_rtok = 0
        total_cost = 0.0
        has_usage = False
        has_rtok = False
        has_cost = False
        last_raw = ""
        last_trace: str | None = None

        expected_keys = set((game.get("valid_actions") or {}).get("fields", {}).keys())
        last_exc: Exception | None = None

        for attempt in range(self.max_retries + 1):
            raw_text = ""
            got_response = False
            try:
                resp = comp_fn(messages=messages, **self._completion_kwargs())
                got_response = True
                raw_text = resp.choices[0].message.content or ""
                last_raw = raw_text

                # Record token usage and cost immediately so failed parse/validation attempts
                # are still accurately accounted for:
                pre_meta = self._extract_usage_and_trace(resp, None)
                if pre_meta["input_tokens"] is not None:
                    total_in += pre_meta["input_tokens"]
                    has_usage = True
                if pre_meta["output_tokens"] is not None:
                    total_out += pre_meta["output_tokens"]
                    has_usage = True
                if pre_meta["reasoning_tokens"] is not None:
                    total_rtok += pre_meta["reasoning_tokens"]
                    has_rtok = True
                if pre_meta["cost_usd"] is not None:
                    total_cost += pre_meta["cost_usd"]
                    has_cost = True

                action, inline_thought = extract_json_and_thought(
                    raw_text,
                    preferred_keys=expected_keys or None,
                )
                last_trace = pre_meta["reasoning_trace"] or inline_thought

                action = cap_outgoing_message(action)
                valid, err = self._validate_locally(game, action)
                if not valid:
                    raise ValueError(f"Action rejected by game rules: {err}")

                self._set_telemetry(
                    {
                        "move_source": "llm",
                        "prompt_format": "stateless_turn",
                        "prompt_rendered": prompt_str,
                        "raw_model_output": last_raw,
                        "reasoning_trace": last_trace,
                        "input_tokens": total_in if has_usage else None,
                        "output_tokens": total_out if has_usage else None,
                        "reasoning_tokens": total_rtok if has_rtok else None,
                        "cost_usd": total_cost if has_cost else None,
                        "retry_count": attempt,
                    }
                )
                return action
            except Exception as exc:
                if _is_non_retryable_provider_error(exc):
                    raise
                safe_err = _scrub_error_text(exc)
                logger.warning(
                    "LLMPlayer(%s) attempt %d/%d failed: %s",
                    self.agent_id,
                    attempt + 1,
                    self.max_retries + 1,
                    safe_err,
                )
                last_exc = exc
                if attempt < self.max_retries:
                    if got_response:
                        messages.append({"role": "assistant", "content": raw_text or "<empty>"})
                        messages.append(
                            {
                                "role": "user",
                                "content": (
                                    f"Your reply was not a valid action ({safe_err}). "
                                    f"Reply with ONLY a valid JSON object matching {json.dumps(game['valid_actions'])}."
                                ),
                            }
                        )
                    elif self._completion_fn is None:
                        time.sleep(min(8.0, 0.25 * (2**attempt)))

        if self.fallback is None:
            raise RuntimeError(
                f"LLMPlayer({self.agent_id}) exhausted {self.max_retries + 1} attempts"
            ) from last_exc

        self._set_telemetry(
            {
                "move_source": "heuristic_fallback",
                "prompt_format": "stateless_turn",
                "prompt_rendered": prompt_str,
                "raw_model_output": last_raw or None,
                "reasoning_trace": last_trace,
                "input_tokens": total_in if has_usage else None,
                "output_tokens": total_out if has_usage else None,
                "reasoning_tokens": total_rtok if has_rtok else None,
                "cost_usd": total_cost if has_cost else None,
                "retry_count": self.max_retries + 1,
            }
        )
        if callable(self.fallback):
            return self.fallback(game)
        return heuristic_action(
            game["game_family"],
            game["game_state"],
            game["your_player"],
            valid_actions=game.get("valid_actions"),
        )
