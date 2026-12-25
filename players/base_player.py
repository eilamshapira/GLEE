import ast
import re
import json
import time
from datetime import datetime, timezone
from abc import ABC, abstractmethod


# Matches a full <think>...</think> / <thinking>...</thinking> reasoning block.
_THINK_BLOCK_RE = re.compile(r'<think(?:ing)?>.*?</think(?:ing)?>', re.DOTALL | re.IGNORECASE)
# Matches an unclosed reasoning block (truncated trace) from the tag to the end.
_THINK_OPEN_RE = re.compile(r'<think(?:ing)?>.*$', re.DOTALL | re.IGNORECASE)
# Matches any stray reasoning tag left behind.
_THINK_TAG_RE = re.compile(r'</?think(?:ing)?>', re.IGNORECASE)
# Matches markdown code fences (```json ... ``` or bare ```).
_FENCE_RE = re.compile(r'```[a-zA-Z]*', re.IGNORECASE)


class Player(ABC):
    @staticmethod
    def extract_action_text(text):
        """Return a copy of an LLM response with reasoning traces and markdown
        code fences removed, so JSON extraction / format checking never trips on
        braces that appear inside a <think> block or a ```json fence. Also
        normalizes near-miss action JSON that models emit persistently (measured
        in Phase-2 collection): digit separators (1_000_000 / 1,000,000) and
        Python-style dict literals ({'a': 1} -> {"a": 1}, via the safe
        ast.literal_eval). The RAW response is still kept for logging/training —
        this only affects parsing."""
        if not text:
            return text
        cleaned = _THINK_BLOCK_RE.sub(' ', text)
        cleaned = _THINK_OPEN_RE.sub(' ', cleaned)
        cleaned = _THINK_TAG_RE.sub(' ', cleaned)
        cleaned = _FENCE_RE.sub(' ', cleaned).replace('```', ' ')
        cleaned = re.sub(r'(?<=\d)[_,](?=\d{3}\b)', '', cleaned)
        m = re.search(r'\{.*\}', cleaned, re.DOTALL)
        if m:
            frag = m.group()
            fixed = None
            try:
                json.loads(frag, strict=False)
            except Exception:
                try:
                    obj = ast.literal_eval(frag)
                    if isinstance(obj, dict):
                        fixed = json.dumps(obj)
                except Exception:
                    # JS-style bare keys ({decision: "yes"}): quote them, but
                    # substitute ONLY if the result actually parses — so free
                    # text that merely looks key-ish can never be corrupted.
                    candidate = re.sub(r'([{,]\s*)([A-Za-z_]\w*)(\s*:)',
                                       r'\1"\2"\3', frag)
                    try:
                        if isinstance(json.loads(candidate, strict=False), dict):
                            fixed = candidate
                    except Exception:
                        pass
            if fixed is not None:
                cleaned = cleaned[:m.start()] + fixed + cleaned[m.end():]
        return cleaned.strip()

    def __init__(self, public_name, delta=None, player_id=0):
        self.public_name = public_name
        self.delta = delta
        self.buffer = ""
        self.response = ""
        self.text_response = ""
        self.reasoning_content = None
        self.user_name = "user"
        self.messages = list()
        self.history = []
        self.reasoning_history = []
        # Full-fidelity record of every provider call this game (all attempts,
        # incl. format-failures and errors): raw response object, usage/token
        # counts, reasoning trace, cost. Saved by DataLogger as
        # raw_calls_player_N.jsonl — the asset for follow-up research/training.
        self.call_records = []
        self.req_offer_text = ""
        self.req_decision_text = ""
        self.last_action_json = None
        self.player_id = player_id
        self.rules = ""
        self.timeout = None
        self.game_params = {}
        self.timeout = None

        print(f"Prompt to {self.public_name} will \033[{91 + self.player_id}mbe colored\033[0m.")

    def act(self, format_checker, decision=False):
        prompt = self.buffer.strip()
        assert prompt, "Prompt is empty."
        self.add_message(prompt, self.user_name)
        # print the prompt in red
        print(f"\033[{91 + self.player_id}m{prompt}\033[0m")
        self.response = self.get_text_answer(format_checker, decision)

        # Log raw response before validation
        print(f"[RESPONSE] Player {self.public_name} raw response:")
        print(f"  {self.response[:500] if self.response else '(empty response)'}")

        # Strip reasoning traces / code fences before any parsing so a brace
        # inside a <think> block or a ```json fence can't corrupt extraction.
        # self.response stays raw (logged in full for training).
        parse_text = self.extract_action_text(self.response)

        # Handle both old boolean and new tuple format from format_checker
        format_check_result = format_checker(parse_text)

        if isinstance(format_check_result, tuple):
            # New format: (is_valid, error_message)
            is_valid, error_message = format_check_result
        else:
            # Legacy format: just boolean
            is_valid = format_check_result
            error_message = "Unknown validation error"

        # Detailed error logging before assertion
        if not is_valid:
            print(f"[FORMAT_ERROR] Player {self.public_name} format validation failed")
            print(f"  Error: {error_message}")
            print(f"  Raw response: {self.response}")
            print(f"  Decision mode: {decision}")

            # Provide recovery suggestions for common errors
            if "JSON parse error" in error_message:
                print(f"  Suggestion: Check if response contains valid JSON")
            elif "Missing required key" in error_message:
                print(f"  Suggestion: Check if prompt clearly specifies required fields")
            elif "No JSON object found" in error_message:
                print(f"  Suggestion: LLM response did not include JSON - check prompt format instructions")

        assert is_valid, f"Invalid format: {error_message}"

        action = re.search(r'\{.*?\}', parse_text, re.DOTALL)
        action = action.group() if action else ""
        action = re.sub(r"(?<=\d),(?=\d{3})", "", action)

        for i in range(2):
            try:
                # strict=False: accept literal newlines/tabs inside JSON strings
                # (free-text "message" fields often contain them).
                self.last_action_json = json.loads(action, strict=False)
                # for each value in the JSON, check if it is a number save as string. if it is, change it float
                for key, value in self.last_action_json.items():
                    if isinstance(value, str) and value.replace("$", "").replace(".", "", 1).isdigit():
                        self.last_action_json[key] = float(value.replace("$", ""))
                break
            except json.JSONDecodeError:
                if "$" in action:
                    action = action.replace("$", "")
                else:
                    print(f"[JSON_ERROR] Failed to parse JSON for player {self.public_name}")
                    print(f"  Attempted: {action[:200]}")
                    raise ValueError(f"Invalid JSON format: {action[:100]}")
        else:
            raise ValueError("Invalid JSON format.")
        self.history.append((prompt, self.response))
        # Keep the reasoning trace (if the model returned one) aligned with history,
        # so the full conversation — including thinking — can be saved for training.
        self.reasoning_history.append(getattr(self, 'reasoning_content', None))
        self.buffer = ""

    @abstractmethod
    def add_message(self, message, role):
        pass

    def record_llm_call(self, *, model, attempt, started, status, request_kwargs=None,
                        system_message=None, n_messages=None, response=None, error=None):
        """Append one provider-call record (called once per completion attempt,
        successful or not). Everything the provider returned goes in verbatim —
        the conversation itself lives in history/log_player_N.csv, so the request
        side stores only kwargs + system message (turns are reconstructable)."""
        rec = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "latency_ms": int((time.time() - started) * 1000),
            "model_requested": model,
            "attempt": attempt,
            "status": status,  # ok | format_fail | error
            "n_conv_messages": n_messages,
            "system_message": system_message,
            "request_kwargs": request_kwargs,
        }
        if response is not None:
            try:
                rec["response_raw"] = response.model_dump()
            except Exception:
                try:
                    rec["response_raw"] = json.loads(response.json())
                except Exception:
                    rec["response_raw"] = str(response)
            try:
                rec["cost_usd"] = (getattr(response, "_hidden_params", {}) or {}).get("response_cost")
            except Exception:
                rec["cost_usd"] = None
        if error is not None:
            rec["error"] = str(error)[:2000]
        self.call_records.append(rec)

    def clean_history(self):
        assert self.buffer == "", "Buffer is not empty."
        self.history = []
        self.reasoning_history = []
        self.call_records = []

    def end_chat(self):
        self.buffer = ""
        self.clean_conv()
        print(f"The chat with {self.public_name} has ended.")

    def add_to_buffer(self, text):
        self.buffer += text

    def new_chat(self):
        print(f"New chat started with {self.public_name}.")

    @abstractmethod
    def get_text_answer(self, format_checker, decision=False):
        pass

    @abstractmethod
    def clean_conv(self):
        pass

    def set_system_message(self, message):
        raise NotImplementedError

    def edit_system_message(self, format_requested):
        new_prompt = self.rules.strip() + "\n" + format_requested.strip()
        new_prompt = new_prompt.strip()
        self.set_system_message(new_prompt)
        print("System:", new_prompt)

    def set_game_params(self, params):
        self.game_params = params
