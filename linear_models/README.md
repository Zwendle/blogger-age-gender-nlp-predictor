# Linear models (Naive Bayes and logistic regression)

This folder holds the project's statistical baselines. It predicts each blogger's age group (13-17, 23-27, 33+) and gender from all of their posts, using bag-of-words and TF-IDF features with multinomial Naive Bayes and logistic regression. It uses the same data, author split and post cleaning as the LLM and DistilBERT experiments, so all three model families are tested on the same bloggers.

Everything is in one notebook, [`model.ipynb`](model.ipynb). It is saved with its outputs, so you can read every result on GitHub without running anything.

## How to run

Python 3.10 or newer. From the repo root:

```
pip install -r linear_models/requirements.txt
jupyter nbconvert --to notebook --execute --inplace linear_models/model.ipynb
```

Or open `linear_models/model.ipynb` in Jupyter or VS Code and choose *Run All*. The notebook moves to the repo root on start, so it works from either place.

- **Data:** read from `data/blogs/` (the Blog Authorship Corpus, already in this repo). The split is the team's `llm/data/split.csv`.
- **Time and memory:** about 20 to 25 minutes on a laptop (tested on an Apple M4 with 16 GB of RAM, no GPU). No GPU or API key is needed.
- **Internet:** needed once, so NLTK can download its `punkt_tab` tokenizer.
- **Cache:** the first run tokenizes all ~678,000 posts and saves the result to `cache/` (about 1 GB, not committed). Later runs reuse it. Delete `cache/` to start from scratch.
- **Reproducibility:** every model uses a fixed seed (42), so a rerun gives the same numbers.

## What the notebook does

| Section | What it does |
|---|---|
| 3. Experiments | Builds one document per blogger, tokenizes it with NLTK, and makes count and TF-IDF features over unigrams and bigrams (50,000 terms). Tunes Naive Bayes smoothing (α) and logistic regression regularization (C), with and without balanced class weights, on the validation set, then scores each model once on the test set. Shows confusion matrices and each model's top features. |
| 4. Curbing author memorisation | Removes terms that identify a single blogger rather than an age or gender (usernames, spam, one person's pet topics). A term is kept only if at least 20 training bloggers use it and no single blogger accounts for more than 25% of its uses. Repeats the tuning and test evaluation on this vocabulary and compares the results with section 3. **These are the reported models.** |
| 5. Headline model | Scores the models on the exact 500 excerpts (~500 tokens each) that the LLM saw (`llm/data/llm_sample.csv`), for a like-for-like comparison. Also reports the fairness gap (age macro-F1 for female minus male bloggers) and training and inference time, and draws the age confusion-matrix figure used in the report. |
| 6. Save results | Writes metrics and predictions in the same format as `llm/results/`. |

The best linear model is **balanced logistic regression on TF-IDF** (section 4 vocabulary; C = 10 for age, C = 3 for gender).

## Results

Test macro-F1 for the reported models (section 4):

| Model | Age, full test | Age, 500 excerpts | Gender, full test | Gender, 500 excerpts |
|---|---|---|---|---|
| Naive Bayes, counts | 0.592 | 0.550 | 0.687 | 0.676 |
| Naive Bayes, TF-IDF | 0.618 | 0.579 | 0.705 | 0.698 |
| Logistic regression, TF-IDF | 0.794 | 0.692 | 0.833 | 0.792 |
| **Logistic regression, TF-IDF, balanced** | **0.794** | **0.700** | **0.833** | **0.792** |

"Full test" is all 1,932 test bloggers with all their text. "500 excerpts" is the LLM's sample.

## Files

| File | What it is |
|---|---|
| `model.ipynb` | The whole pipeline: data loading, features, tuning, evaluation, figures and saving results |
| `requirements.txt` | Python packages needed to run the notebook |
| `results/<model>/metrics.json` | Accuracy, macro-F1, per-class precision/recall/F1, confusion matrix, age fairness gap, chosen hyperparameters and time, for `age_full`, `age_excerpts`, `gender_full` and `gender_excerpts` |
| `results/<model>/predictions.csv` | Every prediction: `blogger_id, task, setting, true, pred` |
| `results/run_info.json` | Split, vocabulary settings, hardware and library versions |
| `figures/age_confusion_comparison.png` | Age confusion matrices: logistic regression (full test and 500 excerpts) next to five-shot Llama |
| `figures/confusion_matrix.png`, `figures/confusion_matrix_nb_count.png` | Confusion matrices for section 3's best model and for Naive Bayes on counts |

The four model folders are `nb_counts`, `nb_tfidf`, `lr_tfidf` and `lr_tfidf_balanced`.
