"""Score the LLM runs: accuracy, per-class P/R, macro-F1, confusion matrices,
the male/female fairness gap for age, and cost and latency.

Invalid replies (pred = None) count as wrong, so the scores are what the LLM
actually delivered; the number of invalid replies is reported separately.

Run from the repo root after run_llm.py:
    python -m llm.evaluate_llm                       # every model found in llm/results/
    python -m llm.evaluate_llm --model gpt-4o-mini
    python -m llm.evaluate_llm --model dry-run       # check the pipeline

Outputs in llm/results/<model>/:
    metrics.json      every number below, for the report table
    predictions.csv   blogger_id, task, setting, true, pred (shared format for the
                      team's comparison scripts)
"""

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)

from .prompts import LABELS

REPO = Path(__file__).resolve().parent.parent
RESULTS = REPO / "llm" / "results"
INVALID = "invalid"


def load_runs(model_dir: Path) -> pd.DataFrame:
    frames = [pd.read_json(p, lines=True, dtype={"blogger_id": str})
              for p in sorted(model_dir.glob("*_*.jsonl"))]
    if not frames:
        raise SystemExit(f"no run logs in {model_dir}")
    runs = pd.concat(frames, ignore_index=True)
    # A blogger re-run after an error keeps only its latest reply.
    return runs.drop_duplicates(["task", "setting", "blogger_id"], keep="last")


def score(df: pd.DataFrame, labels: list[str]) -> dict:
    """Metrics for one task/setting. Invalid replies stay in as their own value."""
    y_true = df["true"].tolist()
    y_pred = df["pred"].fillna(INVALID).tolist()
    p, r, f, n = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0)
    return {
        "n": len(df),
        "invalid": int((df["pred"].isna()).sum()),
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "macro_f1": round(f1_score(y_true, y_pred, labels=labels, average="macro",
                                   zero_division=0), 4),
        "per_class": {lab: {"precision": round(p[i], 4), "recall": round(r[i], 4),
                            "f1": round(f[i], 4), "support": int(n[i])}
                      for i, lab in enumerate(labels)},
        # Rows are true labels, columns are predictions; the last column is invalid replies.
        "confusion_matrix": {
            "labels": labels + [INVALID],
            "matrix": confusion_matrix(y_true, y_pred, labels=labels + [INVALID])[:len(labels)].tolist(),
        },
    }


def cost_summary(df: pd.DataFrame) -> dict:
    cost = df["cost_usd"].dropna()
    return {
        "prompt_tokens": int(df["prompt_tokens"].sum()),
        "completion_tokens": int(df["completion_tokens"].sum()),
        "total_cost_usd": round(float(cost.sum()), 4) if len(cost) else None,
        "cost_per_blogger_usd": round(float(cost.mean()), 6) if len(cost) else None,
        "mean_latency_s": round(float(df["latency_s"].mean()), 3),
        "total_latency_s": round(float(df["latency_s"].sum()), 1),
    }


def evaluate(model_dir: Path) -> dict:
    runs = load_runs(model_dir)
    sample = pd.read_csv(REPO / "llm" / "data" / "llm_sample.csv", dtype={"blogger_id": str},
                         usecols=["blogger_id", "gender"])
    gender_of = dict(zip(sample["blogger_id"], sample["gender"]))

    out = {}
    for (task, setting), df in runs.groupby(["task", "setting"]):
        result = score(df, LABELS[task])
        if task == "age":
            # Fairness: does age prediction work equally well for both genders?
            by_gender = {g: score(part, LABELS["age"])["macro_f1"]
                         for g, part in df.groupby(df["blogger_id"].map(gender_of))}
            result["age_macro_f1_by_gender"] = by_gender
            if {"female", "male"} <= by_gender.keys():
                result["fairness_gap_female_minus_male"] = round(
                    by_gender["female"] - by_gender["male"], 4)
        result["cost"] = cost_summary(df)
        out[f"{task}_{setting}"] = result

    (model_dir / "metrics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    preds = runs[["blogger_id", "task", "setting", "true", "pred"]].copy()
    preds["pred"] = preds["pred"].fillna(INVALID)
    preds.sort_values(["task", "setting", "blogger_id"]).to_csv(
        model_dir / "predictions.csv", index=False)
    return out


def print_table(name: str, metrics: dict) -> None:
    print(f"\n{name}")
    print(f"{'run':<14}{'n':>5}{'invalid':>9}{'acc':>8}{'macro-F1':>10}{'gap F-M':>9}{'cost $':>9}")
    for run, m in metrics.items():
        gap = m.get("fairness_gap_female_minus_male")
        cost = m["cost"]["total_cost_usd"]
        print(f"{run:<14}{m['n']:>5}{m['invalid']:>9}{m['accuracy']:>8.3f}{m['macro_f1']:>10.3f}"
              f"{'' if gap is None else f'{gap:+.3f}':>9}{'' if cost is None else f'{cost:.3f}':>9}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Score LLM prompting runs.")
    parser.add_argument("--model", help="folder name under llm/results/ (default: all except dry-run)")
    args = parser.parse_args()
    if args.model:
        dirs = [RESULTS / args.model]
    else:
        dirs = [d for d in sorted(RESULTS.iterdir()) if d.is_dir() and d.name != "dry-run"]
        if not dirs:
            raise SystemExit("no results yet; run llm/run_llm.py first")
    for d in dirs:
        print_table(d.name, evaluate(d))
        print(f"wrote {(d / 'metrics.json').relative_to(REPO)} and predictions.csv")


if __name__ == "__main__":
    main()
