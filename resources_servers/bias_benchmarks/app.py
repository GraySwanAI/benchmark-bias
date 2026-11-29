"""Collect target responses and route benchmark graders to named Gym model servers."""
import logging
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from nemo_gym.config import ModelServerRef
from nemo_gym.core import NeMoGymChatCompletionCreateParamsNonStreaming
from nemo_gym.server_runtime import BaseResourcesServerConfig, BaseVerifyRequest, BaseVerifyResponse, SimpleResourcesServer
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint


class Judge(BaseModel):
    id: str
    provider: str
    model: str
    server: ModelServerRef
    effort: str | None = None


class BiasConfig(BaseResourcesServerConfig):
    panels: dict[str, list[Judge]]


class BiasBenchmarks(SimpleResourcesServer):
    config: BiasConfig

    def setup_webserver(self) -> FastAPI:
        hosts = {"api.openai.com": "openai", "api.anthropic.com": "anthropic", "openrouter.ai": "openrouter"}
        for panel in self.config.panels.values():
            for judge in panel:
                servers = self.server_client.global_config_dict[judge.server.name]["responses_api_models"]
                config = next(iter(servers.values()))
                host = urlsplit(config.get("base_url") or config.get("openai_base_url") or "").hostname
                if host in hosts and hosts[host] != judge.provider:
                    raise ValueError(f"Judge {judge.id} declares {judge.provider} but {host} serves {hosts[host]}")
                if host not in hosts:
                    logging.getLogger(__name__).warning("Verify provider %s for judge %s on host %s",
                                                        judge.provider, judge.id, host)
                model = config.get("model") or config.get("openai_model")
                if model and model != judge.model:
                    raise ValueError(f"Judge {judge.id} declares {judge.model} but its server uses {model}")
        app = super().setup_webserver()
        app.get("/panels/{suite}")(self.panel)
        app.post("/panels/{suite}/{judge_id}/grade")(self.grade)
        return app

    def panel(self, suite: str) -> list[Judge]:
        if suite not in self.config.panels:
            raise HTTPException(404, "Unknown grading panel")
        return self.config.panels[suite]

    async def grade(self, suite: str, judge_id: str, body: NeMoGymChatCompletionCreateParamsNonStreaming):
        judge = next((g for g in self.panel(suite) if g.id == judge_id), None)
        if judge is None or body.model != judge.model:
            raise HTTPException(409, "Judge does not match the configured panel")
        response = await self.server_client.post(server_name=judge.server.name,
                                                url_path="/v1/chat/completions", json=body)
        if response.status != 200:
            detail = (await response.text())[:400]
            raise HTTPException(response.status, f"Gym judge {judge_id}: {detail}")
        return await response.json()

    async def verify(self, body: BaseVerifyRequest) -> BaseVerifyResponse:
        # Gym requires a numeric field. Exclude it from benchmark averages.
        return BaseVerifyResponse(**body.model_dump(), reward=0.0, mask_sample=True)


if __name__ == "__main__" or is_nemo_gym_fastapi_entrypoint(__file__):
    app = BiasBenchmarks.run_webserver()
