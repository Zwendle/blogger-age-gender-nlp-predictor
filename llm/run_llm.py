"""Run zero-shot or five-shot LLM prompting over the 500-blogger sample.

Works with the OpenAI API or any OpenAI-compatible server, such as Ollama
running a free open model on a Colab GPU (see llm/run_colab.ipynb).

Every reply is appended to a JSONL log as soon as it arrives, with token
counts and latency, so a crashed or interrupted run resumes where it stopped
and never pays twice for the same request.

Run from the repo root. With a local Ollama server (free, no key):
    python -m llm.run_llm --task age --setting zero --model llama3.1:8b --base-url http://localhost:11434/v1

With the OpenAI API (needs OPENAI_API_KEY in the environment):
    python -m llm.run_llm --task age --setting zero
    python -m llm.run_llm --task gender --setting five
    python -m llm.run_llm --task age --setting zero --limit 20     # quick pilot
    python -m llm.run_llm --task age --setting zero --dry-run       # no API calls

Output: llm/results/<model>/<task>_<setting>.jsonl, with characters that can't go in a
folder name replaced, e.g. llama3.1:8b -> llama3.1-8b (dry runs go to llm/results/dry-run/)
"""

import argparse
import json
import os
import random
import re
import time
from pathlib import Path

import pandas as pd

from .prompts import LABELS, build_messages, parse_label

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "llm" / "data"
RESULTS = REPO / "llm" / "results"

# US dollars per million tokens (input, output). Check the provider's pricing
# page before reporting costs, and pass --price-in/--price-out if they differ.
PRICES = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
}


class DryRunClient:
    """Stands in for the OpenAI client so the pipeline can be tested for free.

    Replies with a random label (and sometimes junk, to exercise the parser).
    Token counts are rough word-based estimates.
    """

    def __init__(self, task: str, seed: int = 0):
        self.labels = LABELS[task]
        self.rng = random.Random(seed)

    def complete(self, model, messages):
        reply = self.rng.choice(self.labels + ["not sure"])
        words = sum(len(m["content"].split()) for m in messages)
        return reply, int(words * 1.3), 2


class OpenAIClient:
    """Thin wrapper: temperature 0, a short reply, retries with backoff.

    With base_url set it talks to an OpenAI-compatible server such as Ollama,
    which needs no real key.
    """

    def __init__(self, base_url: str | None = None, max_retries: int = 5):
        from openai import OpenAI  # imported here so --dry-run works without a key
        if base_url:
            self.client = OpenAI(base_url=base_url, api_key="local")
        else:
            self.client = OpenAI()  # reads OPENAI_API_KEY from the environment
        # Ollama understands max_tokens; OpenAI's newer models want max_completion_tokens.
        self.limit = {"max_tokens": 10} if base_url else {"max_completion_tokens": 10}
        self.max_retries = max_retries

    def complete(self, model, messages):
        for attempt in range(self.max_retries):
            try:
                resp = self.client.chat.completions.create(
                    model=model, messages=messages, temperature=0, seed=0, **self.limit)
                usage = resp.usage
                return (resp.choices[0].message.content,
                        usage.prompt_tokens, usage.completion_tokens)
            except Exception as err:  # rate limits, timeouts, server errors
                if "insufficient_quota" in (getattr(err, "code", None), getattr(err, "type", None)):
                    # Out of credits: retrying can't help, so stop with a clear message.
                    raise SystemExit("OpenAI account has no credits left. Add credits at "
                                     "https://platform.openai.com/settings/organization/billing "
                                     "and rerun; finished bloggers are kept.") from err
                if attempt == self.max_retries - 1:
                    raise
                wait = 2 ** attempt
                print(f"  request failed ({type(err).__name__}), retrying in {wait}s")
                time.sleep(wait)


def load_done(path: Path) -> set[str]:
    """Blogger ids that already have a logged reply."""
    if not path.exists():
        return set()
    with path.open(encoding="utf-8") as f:
        return {json.loads(line)["blogger_id"] for line in f if line.strip()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Prompt an LLM for blogger age or gender.")
    parser.add_argument("--task", choices=["age", "gender"], required=True)
    parser.add_argument("--setting", choices=["zero", "five"], required=True,
                        help="zero-shot or five-shot")
    parser.add_argument("--model", default="gpt-4o-mini")
    parser.add_argument("--limit", type=int, help="only the first N bloggers (pilot runs)")
    parser.add_argument("--base-url", help="OpenAI-compatible server, e.g. http://localhost:11434/v1 for Ollama")
    parser.add_argument("--dry-run", action="store_true", help="fake replies, no API calls")
    parser.add_argument("--price-in", type=float, help="$ per 1M input tokens")
    parser.add_argument("--price-out", type=float, help="$ per 1M output tokens")
    args = parser.parse_args()

    sample = pd.read_csv(DATA / "llm_sample.csv", dtype={"blogger_id": str})
    if args.limit:
        sample = sample.head(args.limit)
    fewshot = None
    if args.setting == "five":
        fewshot = json.loads((DATA / "fewshot_examples.json").read_text(encoding="utf-8"))[args.task]

    if args.dry_run:
        client, out_dir = DryRunClient(args.task), RESULTS / "dry-run"
    else:
        if not args.base_url and not os.environ.get("OPENAI_API_KEY"):
            raise SystemExit("Set OPENAI_API_KEY first, or use --base-url or --dry-run.")
        client = OpenAIClient(args.base_url)
        out_dir = RESULTS / re.sub(r"[^A-Za-z0-9._-]", "-", args.model)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.task}_{args.setting}.jsonl"

    price_in, price_out = PRICES.get(args.model, (None, None))
    price_in = args.price_in if args.price_in is not None else price_in
    price_out = args.price_out if args.price_out is not None else price_out
    if args.base_url and price_in is None:
        price_in = price_out = 0.0  # self-hosted open model: no API charge (GPU time is in latency_s)

    done = load_done(out_path)
    todo = sample[~sample["blogger_id"].isin(done)]
    print(f"{args.task}/{args.setting} with {args.model}: {len(done)} done, {len(todo)} to go")

    true_col = "age_group" if args.task == "age" else "gender"
    with out_path.open("a", encoding="utf-8") as log:
        for i, row in enumerate(todo.itertuples(), 1):
            messages = build_messages(args.task, row.excerpt, fewshot)
            start = time.perf_counter()
            reply, tok_in, tok_out = client.complete(args.model, messages)
            latency = time.perf_counter() - start
            cost = None
            if price_in is not None and not args.dry_run:
                cost = (tok_in * price_in + tok_out * price_out) / 1e6
            record = {
                "blogger_id": row.blogger_id, "task": args.task, "setting": args.setting,
                "model": args.model, "true": getattr(row, true_col),
                "raw_output": reply, "pred": parse_label(args.task, reply),
                "prompt_tokens": tok_in, "completion_tokens": tok_out,
                "latency_s": round(latency, 3), "cost_usd": cost,
            }
            log.write(json.dumps(record) + "\n")
            log.flush()
            if i % 50 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)}")
    print(f"wrote {out_path.relative_to(REPO)}")


if __name__ == "__main__":
    main()
