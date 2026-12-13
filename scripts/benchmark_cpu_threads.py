"""Benchmark AfriqueQwen CPU thread counts using production JSON generation.

This compares warm inference, not cold model loading. Each trial resets llama.cpp's
KV cache so prompt evaluation is measured consistently. Generated token counts are
computed by the model tokenizer rather than counting stream chunks.
"""

from __future__ import annotations

import gc
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import psutil

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.llm.afrique_qwen import AfriqueQwenLLM, STRUCTURED_RESPONSE_SCHEMA
from src.llm.prompts import SYSTEM_PROMPT

PROMPTS = [
    "Muraho neza, amakuru ki?",
    "Hello, I am feeling a bit stressed with my work today.",
    "Bonjour, je me sens un peu dépassé en ce moment.",
]
THREAD_COUNTS = (4, 6, 8)
TRIALS = 2
MAX_TOKENS = 192


def run_trial(llm: AfriqueQwenLLM, user_text: str, trial: int) -> dict[str, Any]:
    model = llm.load_model()
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_text},
    ]
    prompt_tokens = llm.count_tokens(messages)
    model.reset()
    started = time.perf_counter()
    first_token_at = None
    chunks: list[str] = []
    finish_reason = None
    stream = model.create_chat_completion(
        messages=messages,
        temperature=llm.temperature,
        top_p=llm.top_p,
        max_tokens=MAX_TOKENS,
        stream=True,
        response_format={"type": "json_object", "schema": STRUCTURED_RESPONSE_SCHEMA},
    )
    for chunk in stream:
        choices = chunk.get("choices", [])
        if not choices:
            continue
        choice = choices[0]
        finish_reason = choice.get("finish_reason") or finish_reason
        content = choice.get("delta", {}).get("content", "")
        if content:
            if first_token_at is None:
                first_token_at = time.perf_counter()
            chunks.append(content)
    finished = time.perf_counter()
    raw = "".join(chunks)
    generated_tokens = llm.count_text_tokens(raw) if raw else 0
    ttft = first_token_at - started if first_token_at else finished - started
    decode_s = finished - first_token_at if first_token_at else 0.0
    process = psutil.Process()
    return {
        "trial": trial,
        "prompt_tokens": prompt_tokens,
        "generated_tokens": generated_tokens,
        "ttft_s": round(ttft, 3),
        "decode_s": round(decode_s, 3),
        "total_s": round(finished - started, 3),
        "prompt_tps": round(prompt_tokens / ttft, 2) if ttft else 0.0,
        "generation_tps": round(generated_tokens / decode_s, 2) if decode_s else 0.0,
        "finish_reason": finish_reason,
        "process_rss_gb": round(process.memory_info().rss / 1024**3, 2),
        "system_available_ram_gb": round(psutil.virtual_memory().available / 1024**3, 2),
    }


def main() -> None:
    results: dict[str, Any] = {
        "model": str(AfriqueQwenLLM().model_path),
        "cpu_logical": psutil.cpu_count(logical=True),
        "cpu_physical": psutil.cpu_count(logical=False),
        "system_ram_gb": round(psutil.virtual_memory().total / 1024**3, 2),
        "thread_configs": {},
    }
    for threads in THREAD_COUNTS:
        print(f"Starting {threads}-thread config", flush=True)
        llm = AfriqueQwenLLM(n_ctx=4096, n_threads=threads, max_tokens=MAX_TOKENS)
        llm.load_model()
        trial_results = []
        for index in range(TRIALS):
            prompt = PROMPTS[(threads // 2 + index) % len(PROMPTS)]
            measurement = run_trial(llm, prompt, index + 1)
            measurement["prompt_language_sample"] = prompt
            trial_results.append(measurement)
            print(json.dumps({"threads": threads, **measurement}, ensure_ascii=False), flush=True)
        results["thread_configs"][str(threads)] = {
            "trials": trial_results,
            "median_total_s": round(statistics.median(x["total_s"] for x in trial_results), 3),
            "median_ttft_s": round(statistics.median(x["ttft_s"] for x in trial_results), 3),
            "median_prompt_tps": round(statistics.median(x["prompt_tps"] for x in trial_results), 2),
            "median_generation_tps": round(statistics.median(x["generation_tps"] for x in trial_results), 2),
        }
        del llm
        gc.collect()
    output = PROJECT_ROOT / "benchmarks" / "cpu_threads_latest.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()
