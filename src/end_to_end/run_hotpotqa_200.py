"""All 200 LongBench HotpotQA questions with FP16 weights and five KV-cache policies.

run_e2e_tasks.py uses only the first 50 questions and saves only the average F1, which is too
few to tell the policies apart. This runs all 200, saves every question's F1, and prints paired
bootstrap 95% confidence intervals. Same prompts, scorer and KV settings as run_e2e_tasks.py.

Run from the repo root, on a GPU (~20 minutes on an A100):
    python -m src.end_to_end.run_hotpotqa_200            # writes results/end_to_end/e2e_hotpotqa_200.json
    python -m src.end_to_end.run_hotpotqa_200 --summary  # only print the table from the saved file
    python -m src.end_to_end.run_hotpotqa_200 --n 2      # quick check on 2 questions, nothing saved
"""

import argparse
import json

import numpy as np
from tqdm import tqdm

from src.end_to_end import run_e2e_tasks as T
from src.end_to_end.quantized_weights import load_model
from prototype.adaptive_kv import KeyNormLinearScorer, PositionScorer, RandomScorer, generate
from prototype.real_kv import RealQuantKVCache

OUTPUT_PATH = "results/end_to_end/e2e_hotpotqa_200.json"
POLICIES = {
    "full precision": (PositionScorer, 1.0),
    "static INT2": (PositionScorer, 0.0),
    "key norm 10%": (lambda: KeyNormLinearScorer(T.KEY_NORM_CKPT), 0.1),
    "random 10%": (lambda: RandomScorer(0), 0.1),
    "position 10%": (PositionScorer, 0.1),
}
BOOTSTRAP_SAMPLES, SEED = 10_000, 0


def run(num_examples: int) -> dict:
    model, tokenizer = load_model("models/llama-3-8b-instruct")
    examples = T.hotpotqa_examples(tokenizer, num_examples=num_examples)
    stops = T.stop_token_ids(tokenizer)
    scores = {}
    for name, (make_scorer, budget) in POLICIES.items():
        scorer = make_scorer()
        make_cache = lambda: RealQuantKVCache(
            scorer, budget=budget, low_bits=T.LOW_BITS, group_size=T.GROUP_SIZE,
            window=T.WINDOW, num_sinks=T.NUM_SINKS, config=model.config,
        )
        per_question = []
        for prompt, answers in tqdm(examples, desc=name):
            out = generate(model, tokenizer, prompt, make_cache,
                           max_new_tokens=T.TASKS["hotpotqa"]["max_tokens"], stop_token_ids=stops)
            per_question.append(T.score_prediction("hotpotqa", out["text"], answers))
        scores[name] = per_question
        print(f"{name}: F1 {100 * sum(per_question) / len(per_question):.2f}", flush=True)
    return scores


def summary(scores: dict) -> None:
    """Mean F1 per policy, and paired bootstrap 95% CIs of the differences that matter."""
    f1 = {name: 100 * np.array(values) for name, values in scores.items()}
    n = len(next(iter(f1.values())))
    resample = np.random.default_rng(SEED).integers(0, n, (BOOTSTRAP_SAMPLES, n))

    def ci(x):
        means = x[resample].mean(axis=1)
        return x.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5)

    print(f"\n{n} questions, paired bootstrap ({BOOTSTRAP_SAMPLES} samples), 95% CI")
    for name, x in f1.items():
        print(f"  {name:16s} F1 {x.mean():5.1f}")
    pairs = [("full precision", "static INT2"), ("key norm 10%", "static INT2"),
             ("key norm 10%", "random 10%"), ("key norm 10%", "position 10%")]
    for a, b in pairs:
        mean, low, high = ci(f1[a] - f1[b])
        print(f"  {a} - {b}: {mean:+.1f} [{low:+.1f}, {high:+.1f}]")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=200, help="number of questions (anything under 200 isn't saved)")
    parser.add_argument("--summary", action="store_true", help="only print the summary of the saved results")
    args = parser.parse_args()
    if args.summary:
        with open(OUTPUT_PATH) as f:
            summary(json.load(f))
        return
    scores = run(args.n)
    if args.n == 200:
        with open(OUTPUT_PATH, "w") as f:
            json.dump(scores, f)
        print(f"Saved to {OUTPUT_PATH}")
    summary(scores)


if __name__ == "__main__":
    main()
