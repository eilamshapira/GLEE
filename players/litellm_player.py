from players.base_player import Player
import os
import litellm
import time
from utils.conversation import get_conv_template
import subprocess

class LiteLLMPlayer(Player):
    def __init__(self, public_name, delta=1, player_id=0, **kwargs):
        super().__init__(public_name, delta, player_id)        
        assert 'model_name' in kwargs, 'model_name must be provided'
        init_litellm()
        if "gemini-1.5-pro" in kwargs["model_name"]:
            self.model_name = kwargs["model_name"] + "-002"
        else:
            self.model_name = kwargs["model_name"]
        
        self.conv = get_conv_template("default")
        self.user_name = "user"
        self.model_args = load_model_args(self.model_name)
        # Per-model kwargs hook: a config may pass model_kwargs (e.g.
        # {"reasoning_effort": "high"} or {"max_completion_tokens": 4096}) that
        # are merged into every completion() call for this model.
        extra = kwargs.get('model_kwargs') or {}
        if extra:
            self.model_args.update(extra)

    def add_message(self, message, role='user'):
        if role == 'system':
            self.conv.system_message = message
        else:
            self.conv.append_message(self.conv.roles[0], message)

    def clean_conv(self):
        self.conv.messages = list()

    def get_text_answer(self, format_checker, decision=False):
        count = 0
        self.reasoning_content = None
        while count < 7:
            started = time.time()
            kwargs = self.model_args.copy()
            if self.timeout:
                kwargs['timeout'] = self.timeout
            messages = self.conv.to_openai_api_messages()
            try:
                response = litellm.completion(
                    model=self.model_name,
                    messages=messages,
                    **kwargs
                )
                message = response['choices'][0]['message']
                # Raw content is kept verbatim (logged for training); reasoning
                # models may also return a separate reasoning trace.
                self.text_response = (message.get('content') or "").strip()
                try:
                    self.reasoning_content = message.get('reasoning_content')
                except Exception:
                    self.reasoning_content = None
                # Validate on the cleaned text so <think> blocks / code fences
                # don't cause spurious failures that burn the retry budget.
                # format_checker may return bool OR (is_valid, error) — a tuple
                # is truthy even when is_valid is False, so unpack explicitly.
                clean_text = self.extract_action_text(self.text_response)
                res = format_checker(clean_text)
                ok = bool(res[0]) if isinstance(res, tuple) else bool(res)
                self.record_llm_call(
                    model=self.model_name, attempt=count, started=started,
                    status="ok" if ok else "format_fail",
                    request_kwargs=kwargs, system_message=self.conv.system_message,
                    n_messages=len(messages), response=response)
                if ok:
                    print(self.text_response)
                    # Resend only the cleaned answer on the next turn (never feed
                    # the model its own reasoning trace back).
                    self.conv.append_message(self.conv.roles[1], clean_text)
                    break
            except Exception as e:
                self.record_llm_call(
                    model=self.model_name, attempt=count, started=started,
                    status="error", request_kwargs=kwargs,
                    system_message=self.conv.system_message,
                    n_messages=len(messages), error=e)
                if self.timeout and "timeout" in str(e).lower():
                    raise e
                print(e)
                time.sleep(min(4 ** (count + 1), 60))
            count += 1
        return self.text_response

    def set_system_message(self, message):
        self.conv.system_message = message


def init_litellm():
    # Drop provider-unsupported params (e.g. temperature for o-series reasoning
    # models) instead of raising — so a single call path works across models.
    litellm.drop_params = True
    command = "source litellm/init_litellm.sh && env"
    result = subprocess.run(command, shell=True, capture_output=True, text=True)
    for line in result.stdout.splitlines():
        key_value = line.split("=", 1)
        if len(key_value) == 2:
            os.environ[key_value[0]] = key_value[1]
            

def load_model_args(model_name):
    args = {}
    if "vertex_ai" in model_name and "claude" in model_name:
        args["vertex_location"] = "us-east5"
    if "vertex_ai" in model_name and "mistral" in model_name:
        args["vertex_location"] = "europe-west4"
    return args