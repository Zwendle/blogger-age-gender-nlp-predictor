# LLM prompting (zero-shot and five-shot)

This folder predicts each blogger's age group (13-17, 23-27, 33+) and gender by prompting a GPT model with a ~500-token excerpt of their blog. It's one of the project's three model families, next to the linear models and DistilBERT.

## Setup

Python 3.10 or newer. From the repo root:

```
pip install -r llm/requirements.txt
```

Real runs need an OpenAI API key in the `OPENAI_API_KEY` environment variable. Never commit the key. Everything except `run_llm.py` without `--dry-run` works without one.

## Steps

Run every command from the repo root.

**1. Build the sample** (already done; its output is committed):

```
python -m llm.data_prep
```

This makes the 80/10/10 author split, stratified by age group and gender with seed 42. It draws 500 test bloggers stratified the same way (215 aged 13-17, 211 aged 23-27, 74 aged 33+; 255 female and 245 male). It takes one excerpt of about 500 whitespace tokens per blogger, starting at a random post that's fixed per blogger. 37 bloggers wrote less than that and get all their text. It also picks five fixed training examples per task for five-shot prompting.

If the team already has a split file, rerun it with `--split-file path/to/split.csv` (columns `blogger_id,split`), so every model is tested on the same bloggers.

**2. Run the model**, once per task and setting:

```
python -m llm.run_llm --task age    --setting zero
python -m llm.run_llm --task age    --setting five
python -m llm.run_llm --task gender --setting zero
python -m llm.run_llm --task gender --setting five
```

Add `--limit 20` for a cheap pilot, or `--dry-run` to test the pipeline with fake replies and no API calls. Each reply is logged as soon as it arrives, so you can rerun a command after a crash and it continues where it stopped. The default model is `gpt-4o-mini` (temperature 0, 10-token cap). Use `--model` to change it, and `--price-in`/`--price-out` ($ per 1M tokens) if the prices in `run_llm.py` are out of date.

**3. Score it:**

```
python -m llm.evaluate_llm
```

This prints a summary table and writes `llm/results/<model>/metrics.json` and `predictions.csv`.

## Files

| File | What it is |
|---|---|
| `data_prep.py` | Parses blogs, makes the split, samples bloggers and excerpts, picks few-shot examples |
| `prompts.py` | Prompt wording and the parser that maps a reply to exactly one label |
| `run_llm.py` | Calls the API, logs replies, tokens, latency and cost |
| `evaluate_llm.py` | Accuracy, per-class precision/recall, macro-F1, confusion matrices, fairness gap, cost |
| `data/llm_sample.csv` | The 500 test bloggers with their labels and excerpts |
| `data/fewshot_examples.json` | The five labelled training excerpts for each task |
| `data/split.csv` | Which split every blogger is in |

## Design choices worth knowing for the report

- **Same text for a fair comparison.** The LLM sees ~500 tokens per blogger, far less than the other models. To compare fairly, score the linear models on `data/llm_sample.csv`'s `excerpt` column as well.
- **Invalid replies count as wrong.** A reply that doesn't name exactly one label is stored as `invalid`, counted in `metrics.json`, and scored as an error rather than guessed.
- **Few-shot examples are fixed.** Every query sees the same five examples in the same order. Each class appears at least once, and the order is mixed so the last example's label isn't the answer.
- **Fairness.** For the age task, `metrics.json` reports macro-F1 separately for female and male bloggers and their difference (`fairness_gap_female_minus_male`).
- **Cost.** Token counts come from the API response. Dollar cost uses the price table in `run_llm.py`. A five-shot run sends about 4,300 input tokens per blogger, against about 750 for zero-shot (rough estimates; the real counts are logged).

## Shared output format

`predictions.csv` has `blogger_id, task, setting, true, pred`. Using the same columns for the linear and DistilBERT predictions lets one comparison script read all three.
