# DistilBERT fine-tuning

This folder fine-tunes [`distilbert-base-uncased`](https://huggingface.co/distilbert-base-uncased) to predict each blogger's age group (13-17, 23-27, 33+) and gender. It uses the same data, author split (`llm/data/split.csv`) and post cleaning as the LLM and linear-model experiments, and the same scoring function as the LLM (`llm/evaluate_llm.py`), so all three model families are tested on the same bloggers and measured the same way.

There are three runs: age with a class-weighted loss, age without, and gender. They were trained on a free Colab T4 GPU, and their results are committed in `results/`.

## How it works

DistilBERT reads at most 512 tokens at a time, but one blogger can write hundreds of thousands of words. So:

1. **Chunking.** Each blogger's posts are joined, tokenized once, and cut into chunks of 510 WordPiece tokens. Adding the `[CLS]` and `[SEP]` tokens makes 512. Every chunk takes its blogger's labels.
2. **Training.** Each training blogger contributes 3 chunks (`--k 3`), picked at random with a fixed seed per blogger, so prolific bloggers don't dominate. That's 43,410 training chunks.
3. **Picking the best epoch.** After each epoch, the model predicts up to 10 chunks per validation blogger (`--val-cap 10`). It averages the chunk probabilities per blogger, scores blogger-level macro-F1, and keeps the best epoch.
4. **Testing.** The best epoch predicts **every** chunk of every test blogger (37,552 chunks for 1,932 bloggers). A blogger's prediction is the label with the highest average probability across their chunks.

The class-weighted run weights the loss by inverse class frequency. That pushes the model toward the 33+ group, which is about 15% of bloggers.

## Reproducing the results on Colab

This is the route used for the committed results. **It needs a Google account with Google Drive**, because the notebook stores its results, checkpoints and token cache on Drive.

### What you need

- A Google account, signed in to Colab and Google Drive.
- About 2 GB free on Drive. This is an estimate: about 270 MB of model weights (`best.pt`) per run, a resume checkpoint of up to about 800 MB that's deleted when each run finishes, and the token cache.
- About 2 hours of GPU time. Each run took about 31 to 33 minutes to train and 2.5 minutes to score the test set on a T4, plus a one-off tokenization pass at the start.

### Steps

1. Open [`distilbert/run_colab.ipynb` in Colab](https://colab.research.google.com/github/Zwendle/blogger-age-gender-nlp-predictor/blob/main/distilbert/run_colab.ipynb).
2. Choose *Runtime → Change runtime type → T4 GPU*.
3. Choose *Runtime → Run all*.
4. When the **Get the code and connect Google Drive** cell runs, Colab asks for permission to access your Google Drive. Pick your account and allow it. This cell:
   - mounts your Drive at `/content/drive`;
   - clones the repo with only `llm/`, `distilbert/` and `data/blogs/` (about 800 MB, a few minutes);
   - installs `transformers`;
   - replaces `distilbert/results/` and `distilbert/cache/` with links to `MyDrive/blogger-distilbert/results` and `MyDrive/blogger-distilbert/cache`, so everything the runs write goes to Drive.
5. The **three runs** cell trains `age_weighted`, `age_unweighted` and `gender` in turn. The first run tokenizes every blogger and caches the chunks on Drive; the later runs reuse them.
6. The **Summary** cell shows accuracy, macro-F1, per-class recall, the fairness gap, best epoch and timing for each run.
7. The **Download** cell zips `results/` without the `.pt` checkpoints. Unzip it into `distilbert/results/` in your copy of the repo.

### If the session disconnects

Free Colab sessions time out. Reconnect and run all cells again:

- Drive is mounted again, and the links point at the same folders.
- A run with a `metrics.json` already on Drive is skipped.
- An unfinished run continues after its last finished epoch, from `last.pt`. You lose at most the epoch in progress.
- The token cache on Drive is reused, so nothing is tokenized twice.

### Without Google Drive

Drive is only used by the notebook, for storage that outlives the Colab session. `train.py` writes to `distilbert/results/` and `distilbert/cache/` wherever it runs. On Colab without Drive, you'd remove the `drive.mount` line and the linking loop from the setup cell. But then everything is lost if the session disconnects, so a disconnect mid-run means starting over. On any other machine with a GPU, use the local route below.

## Running locally

You need a GPU for this to finish in reasonable time. `train.py` uses CUDA if available, then Apple MPS, then CPU, and only uses mixed precision on CUDA. Python 3.10 or newer, from the repo root:

```
pip install torch transformers pandas scikit-learn
```

Then one command per run:

```
python -m distilbert.train --task age --weighted --out age_weighted
python -m distilbert.train --task age --out age_unweighted
python -m distilbert.train --task gender --out gender
```

These are the exact arguments the notebook uses. The defaults are the settings of the committed runs: 3 epochs, learning rate 2e-5 with linear warmup over the first 10% of steps, batch size 16, `--k 3`, `--val-cap 10`, seed 42.

Without `--out`, results go to `distilbert/results/<task>_<weighted|unweighted>/`. A run that's stopped continues from its last finished epoch when you start it again with the same `--out`.

`.gitignore` ignores `distilbert/cache/`, but not the `.pt` checkpoints. Running locally leaves `best.pt` (about 270 MB) in each results folder, so don't commit it.

## Results

Test set: all 1,932 test bloggers, every chunk.

| Run | Accuracy | Macro-F1 | 33+ recall | Age fairness gap (F − M) | Best epoch | Train time |
|---|---|---|---|---|---|---|
| `age_weighted` | 0.831 | **0.794** | 0.646 | +0.042 | 3 | 32.6 min |
| `age_unweighted` | 0.825 | 0.742 | 0.358 | +0.030 | 3 | 31.3 min |
| `gender` | 0.850 | **0.850** | n/a | n/a | 2 | 31.6 min |

Class weighting lifts 33+ recall from 0.36 to 0.65, for a small loss in 23-27 recall (0.90 to 0.82). That's why it wins on macro-F1. The weighted age run is the one to report.

DistilBERT was only scored on the full test set, not on the LLM's 500 excerpts (`llm/data/llm_sample.csv`). Its numbers compare directly with the linear models' "full test" column, but not with the LLM, which only saw the excerpts.

A rerun should give very close numbers, but maybe not identical ones. The seed fixes the chunk sampling and the shuffling, but GPU arithmetic and library versions can still shift results slightly.

## Files

| File | What it is |
|---|---|
| `data.py` | Reads each blogger's posts (via `llm/data_prep.py`), tokenizes and chunks them, picks chunks per split, and caches them in `cache/` |
| `train.py` | Fine-tunes, picks the best epoch on validation, scores the test set, and writes the results; resumes after a stop |
| `run_colab.ipynb` | Runs all three experiments on a free Colab GPU, with Google Drive for storage |
| `results/<run>/metrics.json` | Accuracy, macro-F1, per-class precision/recall/F1, confusion matrix and, for age, macro-F1 by gender and the fairness gap. The key is `<task>_<weighted or unweighted>`, so the gender run's key is `gender_unweighted`. |
| `results/<run>/predictions.csv` | One row per test blogger: `blogger_id, task, setting, true, pred`, then the averaged probability of each label and `n_chunks`. Here `setting` is the loss (`weighted` or `unweighted`), not the test set as in `linear_models/`. |
| `results/<run>/run_info.json` | Settings, GPU, chunk counts, class weights, validation macro-F1 per epoch, best epoch, and training and test time |
| `cache/` (not committed) | Tokenized chunks, one file per split and setting, e.g. `train_3_42.pkl`. Delete it to re-tokenize. |
