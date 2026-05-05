"""
Ray Serve deployment that wraps vLLM and exposes an OpenAI-compatible HTTP API.

Why Ray Serve in front of vLLM:
  * Per-replica autoscaling driven by request queue depth.
  * Same Ray cluster as training — single observability surface.
  * Can fan out to multi-replica / multi-GPU without code changes.

Endpoints exposed (all OpenAI-compatible):
  POST /v1/chat/completions
  POST /v1/completions
  GET  /v1/models
  GET  /health
"""
from __future__ import annotations

import logging
import os
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from ray import serve

logger = logging.getLogger("ray.serve")

# Path on the pod where GCSFuse mounts the bucket. The RayService manifest
# wires this up.
MODEL_PATH = os.environ.get("MODEL_PATH", "/mnt/checkpoints/gemma-3-1b-dolly/merged")
SERVED_MODEL_NAME = os.environ.get("SERVED_MODEL_NAME", "gemma-3-1b-dolly")
TENSOR_PARALLEL_SIZE = int(os.environ.get("TENSOR_PARALLEL_SIZE", "1"))
GPU_MEMORY_UTILIZATION = float(os.environ.get("GPU_MEMORY_UTILIZATION", "0.85"))
MAX_MODEL_LEN = int(os.environ.get("MAX_MODEL_LEN", "8192"))

app = FastAPI()


@serve.deployment(
    name="vllm-gemma",
    num_replicas=1,
    autoscaling_config={
        "min_replicas": 1,
        "max_replicas": 2,
        "target_ongoing_requests": 8,
    },
    ray_actor_options={"num_gpus": TENSOR_PARALLEL_SIZE, "num_cpus": 4},
    max_ongoing_requests=32,
)
@serve.ingress(app)
class VLLMDeployment:
    """A thin Ray Serve wrapper around vLLM's AsyncLLMEngine + OpenAI handlers."""

    def __init__(self) -> None:
        # Late imports keep the controller process light.
        from vllm import AsyncEngineArgs, AsyncLLMEngine
        from vllm.entrypoints.openai.serving_chat import OpenAIServingChat
        from vllm.entrypoints.openai.serving_completion import OpenAIServingCompletion
        from vllm.entrypoints.openai.serving_models import (
            BaseModelPath,
            OpenAIServingModels,
        )

        logger.info(f"Loading model from {MODEL_PATH}")
        engine_args = AsyncEngineArgs(
            model=MODEL_PATH,
            served_model_name=SERVED_MODEL_NAME,
            tensor_parallel_size=TENSOR_PARALLEL_SIZE,
            gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
            max_model_len=MAX_MODEL_LEN,
            dtype="bfloat16",
            enforce_eager=False,           # CUDA graphs on; faster steady-state
            disable_log_requests=True,
            trust_remote_code=False,
        )
        self.engine = AsyncLLMEngine.from_engine_args(engine_args)

        # OpenAI-compatible serving plumbing — vLLM ships these helpers.
        model_paths = [BaseModelPath(name=SERVED_MODEL_NAME, model_path=MODEL_PATH)]
        # vLLM's OpenAIServingModels signature has shifted across releases; we
        # adapt to whatever the installed version expects.
        try:
            self.models = OpenAIServingModels(
                engine_client=self.engine,
                model_config=None,
                base_model_paths=model_paths,
            )
        except TypeError:  # older signature
            self.models = OpenAIServingModels(
                self.engine, base_model_paths=model_paths
            )

        self.chat = OpenAIServingChat(
            self.engine,
            model_config=None,
            models=self.models,
            response_role="assistant",
            request_logger=None,
            chat_template=None,
        )
        self.completion = OpenAIServingCompletion(
            self.engine,
            model_config=None,
            models=self.models,
            request_logger=None,
        )
        logger.info("vLLM engine ready")

    # ---- Health -------------------------------------------------------------

    @app.get("/health")
    async def health(self) -> Response:
        return Response(status_code=200, content="ok")

    # ---- OpenAI: list models -----------------------------------------------

    @app.get("/v1/models")
    async def list_models(self) -> JSONResponse:
        models = await self.models.show_available_models()
        return JSONResponse(content=models.model_dump())

    # ---- OpenAI: chat completions ------------------------------------------

    @app.post("/v1/chat/completions")
    async def chat_completions(self, request: Request) -> Response:
        from vllm.entrypoints.openai.protocol import ChatCompletionRequest

        body = await request.json()
        chat_req = ChatCompletionRequest(**body)
        result = await self.chat.create_chat_completion(chat_req, request)
        return self._render(result)

    # ---- OpenAI: completions -----------------------------------------------

    @app.post("/v1/completions")
    async def completions(self, request: Request) -> Response:
        from vllm.entrypoints.openai.protocol import CompletionRequest

        body = await request.json()
        comp_req = CompletionRequest(**body)
        result = await self.completion.create_completion(comp_req, request)
        return self._render(result)

    # ------------------------------------------------------------------------

    @staticmethod
    def _render(result: Any) -> Response:
        # vLLM returns either a Pydantic response, an error object, or an
        # async generator (when streaming).
        from vllm.entrypoints.openai.protocol import ErrorResponse

        if isinstance(result, ErrorResponse):
            return JSONResponse(content=result.model_dump(), status_code=result.code)
        if hasattr(result, "model_dump"):
            return JSONResponse(content=result.model_dump())
        # Streaming case
        return StreamingResponse(content=result, media_type="text/event-stream")


# Top-level handle that the RayService manifest's `import_path` points at.
deployment = VLLMDeployment.bind()
