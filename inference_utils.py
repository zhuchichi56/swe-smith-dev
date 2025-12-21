from __future__ import annotations

import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Sequence, Tuple

from azure.identity import AzureCliCredential, get_bearer_token_provider
from loguru import logger
from openai import AzureOpenAI
import os
from dataclasses import dataclass


DEFAULT_INPUT_PATH = "/home/v-hezhu2/FANNO-Tool-Dev/data/unlabel_data.jsonl"
DEFAULT_OUTPUT_PATH = "/home/v-hezhu2/FANNO-Tool-Dev/synthetic_data.jsonl"
DEFAULT_TARGET_CONVERSATIONS = 1000
DEFAULT_MAX_TURNS = 10
DEFAULT_MIN_QUALITY_SCORE = 7
DEFAULT_MODEL = os.environ.get("STORY_MODEL", "gpt-4o")
DEFAULT_TENANT_ID = os.environ.get("AZURE_TENANT_ID", "72f988bf-86f1-41af-91ab-2d7cd011db47")
DEFAULT_API_VERSION = os.environ.get("AZURE_API_VERSION", "2024-12-01-preview")
DEFAULT_MAX_RETRIES = 5
DEFAULT_TEMPERATURE = 0.7
DEFAULT_MAX_COMPLETION_TOKENS = 2000
DEFAULT_PARALLEL_COMPLETION_TOKENS = 512
DEFAULT_INFERENCE_WORKERS = 8


@dataclass
class InferenceConfig:
    model: str = DEFAULT_MODEL
    tenant_id: str = DEFAULT_TENANT_ID
    api_version: str = DEFAULT_API_VERSION
    max_retries: int = DEFAULT_MAX_RETRIES
    temperature: float = DEFAULT_TEMPERATURE
    max_tokens: int = DEFAULT_MAX_COMPLETION_TOKENS
    parallel_max_tokens: int = DEFAULT_PARALLEL_COMPLETION_TOKENS
    workers: int = DEFAULT_INFERENCE_WORKERS
    


def get_endpoints() -> dict:
    gpt_4o = [
        {"endpoints": "https://conversationhubeastus.openai.azure.com/", "speed": 150, "model": "gpt-4o"},
        {"endpoints": "https://conversationhubeastus2.openai.azure.com/", "speed": 150, "model": "gpt-4o"},
        {"endpoints": "https://conversationhubnorthcentralus.openai.azure.com/", "speed": 150, "model": "gpt-4o"},
        {"endpoints": "https://conversationhubsouthcentralus.openai.azure.com/", "speed": 150, "model": "gpt-4o"},
        {"endpoints": "https://conversationhubwestus.openai.azure.com/", "speed": 150, "model": "gpt-4o"},
        {"endpoints": "https://readineastus.openai.azure.com/", "speed": 150, "model": "gpt-4o"},
        {"endpoints": "https://readineastus2.openai.azure.com/", "speed": 150, "model": "gpt-4o"},
        {"endpoints": "https://readinnorthcentralus.openai.azure.com/", "speed": 150, "model": "gpt-4o"},
        {"endpoints": "https://readinwestus.openai.azure.com/", "speed": 150, "model": "gpt-4o"},
        {"endpoints": "https://conversationhubeastus.openai.azure.com/", "speed": 450, "model": "gpt-4o-global"},
        {"endpoints": "https://conversationhubeastus2.openai.azure.com/", "speed": 450, "model": "gpt-4o-global"},
        {"endpoints": "https://conversationhubnorthcentralus.openai.azure.com/", "speed": 450, "model": "gpt-4o-global"},
        {"endpoints": "https://conversationhubsouthcentralus.openai.azure.com/", "speed": 450, "model": "gpt-4o-global"},
        {"endpoints": "https://readineastus.openai.azure.com/", "speed": 450, "model": "gpt-4o-global"},
        {"endpoints": "https://readineastus2.openai.azure.com/", "speed": 450, "model": "gpt-4o-global"},
        {"endpoints": "https://readinnorthcentralus.openai.azure.com/", "speed": 450, "model": "gpt-4o-global"},
        {"endpoints": "https://readinwestus.openai.azure.com/", "speed": 450, "model": "gpt-4o-global"},
    ]
    gpt_4o_mini = [
        {"endpoints": "https://conversationhubeastus.openai.azure.com/", "speed": 150, "model": "gpt-4o-mini"},
        {"endpoints": "https://conversationhubeastus2.openai.azure.com/", "speed": 150, "model": "gpt-4o-mini"},
        {"endpoints": "https://conversationhubnorthcentralus.openai.azure.com/", "speed": 150, "model": "gpt-4o-mini"},
        {"endpoints": "https://conversationhubsouthcentralus.openai.azure.com/", "speed": 150, "model": "gpt-4o-mini"},
        {"endpoints": "https://conversationhubswedencentral.openai.azure.com/", "speed": 150, "model": "gpt-4o-mini"},
        {"endpoints": "https://conversationhubwestus.openai.azure.com/", "speed": 150, "model": "gpt-4o-mini"},
        {"endpoints": "https://readineastus.openai.azure.com/", "speed": 150, "model": "gpt-4o-mini"},
        {"endpoints": "https://readineastus2.openai.azure.com/", "speed": 150, "model": "gpt-4o-mini"},
        {"endpoints": "https://readinnorthcentralus.openai.azure.com/", "speed": 150, "model": "gpt-4o-mini"},
        {"endpoints": "https://readinwestus.openai.azure.com/", "speed": 150, "model": "gpt-4o-mini"},
        {"endpoints": "https://malicata-azure-ai-foundry.cognitiveservices.azure.com/", "speed": 150, "model": "gpt-4o-mini"},
    ]
    gpt_4_turbo = [
        {"endpoints": "https://conversationhubeastus2.openai.azure.com/", "speed": 150, "model": "gpt-4-turbo"},
        {"endpoints": "https://conversationhubswedencentral.openai.azure.com/", "speed": 150, "model": "gpt-4-turbo"},
        {"endpoints": "https://readineastus2.openai.azure.com/", "speed": 150, "model": "gpt-4-turbo"},
        {"endpoints": "https://readinswedencentral.openai.azure.com/", "speed": 150, "model": "gpt-4-turbo"},
    ]
    gpt_4_1 = [
        {"endpoints": "https://conversationhubnorthcentralus.openai.azure.com/", "speed": 150, "model": "gpt-4.1-DZS"},
        {"endpoints": "https://conversationhubsouthcentralus.openai.azure.com/", "speed": 150, "model": "gpt-4.1-DZS"},
        {"endpoints": "https://conversationhubswedencentral.openai.azure.com/", "speed": 150, "model": "gpt-4.1-DZS"},
        {"endpoints": "https://readinnorthcentralus.openai.azure.com/", "speed": 150, "model": "gpt-4.1-DZS"},
        {"endpoints": "https://conversationhubeastus2.openai.azure.com/", "speed": 150, "model": "gpt-4.1-global"},
        {"endpoints": "https://conversationhubnorthcentralus.openai.azure.com/", "speed": 150, "model": "gpt-4.1-global"},
        {"endpoints": "https://conversationhubswedencentral.openai.azure.com/", "speed": 150, "model": "gpt-4.1-global"},
        {"endpoints": "https://readinnorthcentralus.openai.azure.com/", "speed": 150, "model": "gpt-4.1-global"},
    ]
    gpt_5 = [
        {"endpoints": "https://conversationhubeastus2.openai.azure.com/", "speed": 150, "model": "gpt-5-global"},
    ]
    return {
        "gpt-4o": gpt_4o,
        "gpt-4o-mini": gpt_4o_mini,
        "gpt-4-turbo": gpt_4_turbo,
        "gpt-4.1": gpt_4_1,
        "gpt-5": gpt_5,
    }


def select_endpoint(model_name: str) -> dict:
    azure_endpoints = get_endpoints()
    entries = azure_endpoints[model_name]
    candidates = [e for e in entries if e.get("speed", 0) > 0 and e.get("endpoints")]
    weights = [e["speed"] for e in candidates]
    chosen = random.choices(candidates, weights=weights, k=1)[0]
    return chosen


def get_client(
    model_name: str | None = None,
    tenant_id: str | None = None,
    api_version: str | None = None,
    max_retries: int | None = None,
    config: InferenceConfig | None = None,
) -> Tuple[AzureOpenAI, str]:
    cfg = config or InferenceConfig()
    resolved_model_name = model_name or cfg.model
    azure_ad_token_provider = get_bearer_token_provider(
        AzureCliCredential(tenant_id=tenant_id or cfg.tenant_id),
        "https://cognitiveservices.azure.com/.default",
    )
    selected = select_endpoint(resolved_model_name)
    client = AzureOpenAI(
        azure_endpoint=selected["endpoints"],
        azure_ad_token_provider=azure_ad_token_provider,
        api_version=api_version or cfg.api_version,
        max_retries=max_retries if max_retries is not None else cfg.max_retries,
    )
    return client, selected["model"]


def client_parallel_inference(
    prompts: Sequence[str],
    model_name: str | None = None,
    max_tokens: int | None = None,
    temperature: float | None = None,
    tenant_id: str | None = None,
    api_version: str | None = None,
    max_retries: int | None = None,
    workers: int | None = None,
    config: InferenceConfig | None = None,
) -> List[str]:
    """Parallel-style interface using Azure OpenAI chat completions."""
    if not prompts:
        return []
    cfg = config or InferenceConfig()
    target_model = model_name or cfg.model
    client, resolved_model = get_client(
        model_name=target_model,
        tenant_id=tenant_id,
        api_version=api_version,
        max_retries=max_retries,
        config=cfg,
    )
    resolved_temperature = cfg.temperature if temperature is None else temperature
    send_temperature = None if str(target_model).startswith("gpt-5") else resolved_temperature
    resolved_max_tokens = max_tokens if max_tokens is not None else cfg.parallel_max_tokens
    resolved_workers = workers if workers is not None else cfg.workers

    def _infer(idx: int, prompt: str) -> Tuple[int, str]:
        messages = [{"role": "user", "content": prompt}]
        kwargs = {
            "model": resolved_model,
            "max_completion_tokens": resolved_max_tokens,
            "messages": messages,
        }
        if send_temperature is not None:
            kwargs["temperature"] = send_temperature
        resp = client.chat.completions.create(**kwargs)
        return idx, resp.choices[0].message.content

    outputs: List[str] = ["" for _ in prompts]
    with ThreadPoolExecutor(max_workers=resolved_workers) as ex:
        futures = [ex.submit(_infer, idx, prompt) for idx, prompt in enumerate(prompts)]
        for fut in as_completed(futures):
            idx, text = fut.result()
            outputs[idx] = text
    logger.info(f"Azure inference completed with model {resolved_model}")
    return outputs


__all__ = ["client_parallel_inference", "get_client", "select_endpoint", "get_endpoints"]


if __name__ == "__main__":
    test_prompts = [
        "Say hello in one short sentence.",
        "What is 2 + 2?",
        "Give a one-line summary of the Python programming language.",
        "Name three primary colors.",
        "Write a short haiku about rain.",
        "Translate 'good morning' to Spanish.",
        "What is the capital of France?",
        "Explain what a function is in programming in one sentence.",
        "List two common Git commands.",
        "Provide a short motivational quote.",
    ]
    try:
        outputs = client_parallel_inference(test_prompts)
    except Exception as exc:
        logger.error(f"Test inference failed: {exc}")
        raise
    for idx, (prompt, output) in enumerate(zip(test_prompts, outputs), start=1):
        print(f"[{idx}] Q: {prompt}")
        print(f"[{idx}] A: {output}")
