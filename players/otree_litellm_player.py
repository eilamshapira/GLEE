from players.base_player import Player
import os
import litellm
import time
from utils.conversation import get_conv_template
from players.litellm_player import init_litellm


class OtreeLiteLLMPlayer(Player):
    def __init__(self, public_name, delta=1, player_id=0, **kwargs):
        super().__init__(public_name, delta, player_id)

        init_litellm()
        self.model_name = kwargs.get('model_name', 'gemini-1.5-flash')

        self.conv = get_conv_template("default")
            
        assert self.conv is not None, f"Conversation template not found for model {self.model_name}"

        self.user_name = "user"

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
            kwargs = {}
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
                self.text_response = (message.get('content') or "").strip()
                try:
                    self.reasoning_content = message.get('reasoning_content')
                except Exception:
                    self.reasoning_content = None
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
                print("Error generating content", e)
                time.sleep(1)
            count += 1
        return self.text_response

    def set_system_message(self, message):
        self.conv.system_message = message
