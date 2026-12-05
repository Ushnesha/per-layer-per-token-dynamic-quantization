"""Time the per-token profiling of the KV cache on the test load (for the report).

"Profiling" is the work the cache adds to decide each token's precision: the key norms of every
new token in every layer, then the linear model and picking the top 10%. It's timed on the same
passkey and HotpotQA prompts as run_e2e_tasks.py, with FP16 weights.
"""

import json
import os
import time

import torch

import src.end_to_end.run_e2e_tasks as tasks
from prototype.adaptive_kv import KeyNormLinearScorer, generate
from prototype.real_kv import RealQuantKVCache

OUTPUT_PATH = "results/end_to_end/e2e_profiling_time.json"


def _now() -> float:
    torch.cuda.synchronize()
    return time.perf_counter()


class TimedCache(RealQuantKVCache):
    """RealQuantKVCache that records how long the key norms and the scoring take."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.passes = 0
        self.prompt_seconds = 0.0
        self.generation_seconds = 0.0
        self.prompt_tokens_scored = 0

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        if layer_idx == 0:
            self.passes += 1
            num_new = key_states.shape[-2]
            self._decide_and_quantize(end=min(self.num_tokens + num_new - self.window, self.num_tokens))
            self.num_tokens += num_new

        keys, values = self._store(key_states, value_states, layer_idx, *args, **kwargs)
        start = _now()
        self.key_norms[layer_idx].append(key_states.float().norm(dim=-1).mean(dim=1)[0])
        self._add_time(_now() - start, is_prompt=self.passes == 1)
        return keys, values

    def _decide(self, start_token: int, end_token: int):
        is_prompt = self.prompt_tokens_scored == 0
        if is_prompt:
            self.prompt_tokens_scored = end_token - start_token
        start = _now()
        result = super()._decide(start_token, end_token)
        self._add_time(_now() - start, is_prompt)
        return result

    def _add_time(self, seconds: float, is_prompt: bool) -> None:
        if is_prompt:
            self.prompt_seconds += seconds
        else:
            self.generation_seconds += seconds


def time_task(model, tokenizer, prompts, make_cache, max_new_tokens, stop_text) -> dict:
    rows = []
    for prompt in prompts:
        out = generate(model, tokenizer, prompt, make_cache, max_new_tokens=max_new_tokens,
                       stop_token_ids=tasks.stop_token_ids(tokenizer), stop_text=stop_text)
        cache = out["cache"]
        generated_steps = cache.passes - 1
        if generated_steps == 0:
            continue
        rows.append({
            "prompt_tokens": len(prompt),
            "prompt_tokens_scored": cache.prompt_tokens_scored,
            "prefill_ms": 1000 * out["prefill_seconds"],
            "prompt_profiling_ms": 1000 * cache.prompt_seconds,
            "profiling_ms_per_generated_token": 1000 * cache.generation_seconds / generated_steps,
            "decode_ms_per_token": 1000 * out["decode_seconds_per_token"],
        })

    mean = lambda key: sum(r[key] for r in rows) / len(rows)
    return {
        "prompts": len(rows),
        "average_prompt_tokens": mean("prompt_tokens"),
        "prompt_processing_ms": mean("prefill_ms"),
        "prompt_profiling_ms": mean("prompt_profiling_ms"),
        "prompt_profiling_us_per_token": 1000 * mean("prompt_profiling_ms") / mean("prompt_tokens_scored"),
        "decode_ms_per_token": mean("decode_ms_per_token"),
        "profiling_ms_per_generated_token": mean("profiling_ms_per_generated_token"),
    }


def main() -> None:
    model, tokenizer = tasks.load_model(tasks.WEIGHTS["FP16"][0])
    scorer = KeyNormLinearScorer(tasks.KEY_NORM_CKPT)
    make_cache = lambda: TimedCache(
        scorer,
        budget=0.1,
        low_bits=tasks.LOW_BITS,
        group_size=tasks.GROUP_SIZE,
        window=tasks.WINDOW,
        num_sinks=tasks.NUM_SINKS,
        config=model.config,
    )
    passkey, hotpotqa = tasks.passkey_examples(tokenizer), tasks.hotpotqa_examples(tokenizer)

    generate(model, tokenizer, passkey[-1]["prompt_token_ids"], make_cache, max_new_tokens=8, stop_token_ids=[])

    results = {
        "Passkey": time_task(model, tokenizer, [e["prompt_token_ids"] for e in passkey], make_cache, tasks.OUTPUT_TOKENS, "\n"),
        "HotpotQA": time_task(model, tokenizer, [p for p, _ in hotpotqa], make_cache, tasks.TASKS["hotpotqa"]["max_tokens"], None),
    }

    for name, r in results.items():
        print(f"\n{name}: {r['prompts']} prompts, {r['average_prompt_tokens']:,.0f} tokens on average")
        print(f"Profiling the prompt: {r['prompt_profiling_ms']:.1f} ms per prompt "
              f"({r['prompt_profiling_us_per_token']:.2f} us per token), "
              f"vs. {r['prompt_processing_ms']:.0f} ms to process the prompt")
        print(f"Profiling each new token: {r['profiling_ms_per_generated_token']:.2f} ms, "
              f"vs. {r['decode_ms_per_token']:.1f} ms per generated token "
              f"({100 * r['profiling_ms_per_generated_token'] / r['decode_ms_per_token']:.1f}%)")

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(OUTPUT_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()