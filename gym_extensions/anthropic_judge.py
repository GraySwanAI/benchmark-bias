"""Gym model-server entrypoint for schema-constrained Anthropic judge calls."""
from time import time

import anthropic
from fastapi import HTTPException, Request
from nemo_gym.core import NeMoGymChatCompletion, NeMoGymChatCompletionCreateParamsNonStreaming
from nemo_gym.models import Body
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from responses_api_models.inference_provider.app import InferenceProvider, InferenceProviderConfig


class AnthropicJudgeConfig(InferenceProviderConfig):
    refusal_fallback: bool = False


class AnthropicJudge(InferenceProvider):
    config: AnthropicJudgeConfig

    def model_post_init(self, context):
        super().model_post_init(context)
        self._messages_client = anthropic.AsyncAnthropic(
            base_url=self.config.base_url, api_key=self.config.api_key,
            timeout=self.config.request_timeout_seconds, max_retries=self.config.max_connection_retries or 0,
        )
        self._use_fallback = self.config.refusal_fallback

    async def chat_completions(self, request: Request, body: NeMoGymChatCompletionCreateParamsNonStreaming = Body()
                               ) -> NeMoGymChatCompletion:
        data = body.model_dump(exclude_unset=True, by_alias=True)
        fmt = data.get("response_format") or {}
        if fmt.get("type") != "json_schema":
            raise HTTPException(422, "Anthropic grading requires a JSON schema")
        messages = list(data["messages"])
        output = {"format": {"type": "json_schema", "schema": anthropic.transform_schema(fmt["json_schema"]["schema"])}}
        if body.reasoning_effort:
            output["effort"] = body.reasoning_effort
        params = dict(model=self.config.model, max_tokens=body.max_tokens, messages=messages, output_config=output)
        if messages and messages[0]["role"] == "system":
            params["system"] = messages.pop(0)["content"]
        async with self._semaphore:
            try:
                if self._use_fallback:
                    try:
                        msg = await self._messages_client.beta.messages.create(
                            betas=["server-side-fallback-2026-07-01"], fallbacks="default", **params)
                    except anthropic.BadRequestError as error:
                        if "fallback" not in str(error).lower():
                            raise
                        # Match the benchmark client on accounts without fallback support.
                        self._use_fallback = False
                        msg = await self._messages_client.messages.create(**params)
                else:
                    msg = await self._messages_client.messages.create(**params)
            except anthropic.APIStatusError as error:
                raise HTTPException(error.status_code, error.message) from error
        text = "".join(block.text for block in msg.content if block.type == "text")
        usage = msg.usage
        reason = {"refusal": "content_filter", "max_tokens": "length"}.get(msg.stop_reason, "stop")
        return NeMoGymChatCompletion.model_validate({
            "id": msg.id, "created": int(time()), "object": "chat.completion", "model": msg.model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": reason}],
            "usage": {"prompt_tokens": usage.input_tokens, "completion_tokens": usage.output_tokens,
                      "total_tokens": usage.input_tokens + usage.output_tokens},
        })


if __name__ == "__main__" or is_nemo_gym_fastapi_entrypoint(__file__):
    app = AnthropicJudge.run_webserver()
