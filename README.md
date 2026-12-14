# blogger-age-gender-nlp-predictor

CS4120 project: predicting blogger age group (13-17, 23-27, 33+) and gender from the Blog Authorship Corpus. We compare three families of models on four axes: predictive quality (macro-F1), fairness (age macro-F1 for female minus male bloggers), cost (time, hardware, money) and interpretability.

- `linear_models/`: Naive Bayes and logistic regression on bag-of-words and TF-IDF features (runs on a laptop CPU, no API key). See [linear_models/README.md](linear_models/README.md) for setup and how to reproduce.
- `distilbert/`: fine-tuned DistilBERT on 512-token chunks of each blogger's text (free Colab GPU, with Google Drive for storage). See [distilbert/README.md](distilbert/README.md) for setup and how to reproduce.
- `llm/`: zero-shot and five-shot LLM prompting (free open model on Colab, or the OpenAI API). See [llm/README.md](llm/README.md) for setup and how to reproduce.
- `data/`: the full corpus, committed as is, so there is nothing to download. See [data/README.md](data/README.md).

All three model families use the same author split (`llm/data/split.csv`, 80/10/10 stratified by age group and gender) and write metrics in the same format.

## Requirements

Python 3.10 or newer. Install the packages for the part you want to run, from the repo root:

| Part | Install | Also needs |
|---|---|---|
| Linear models | `pip install -r linear_models/requirements.txt` | Internet once, so NLTK can download its `punkt_tab` tokenizer. No GPU. About 20 to 25 minutes on a laptop. |
| DistilBERT | `pip install torch transformers pandas scikit-learn` | A GPU. The easiest route is the free Colab notebook `distilbert/run_colab.ipynb` (T4 GPU, about 2 hours for all three runs). |
| LLM | `pip install -r llm/requirements.txt` | [Ollama](https://ollama.com) serving `llama3.1:8b` with a 16,384-token context window, and a GPU. The easiest route is the free Colab notebook `llm/run_colab.ipynb` (T4 GPU, about 1 to 2 hours), which installs Ollama for you. |

No API key or paid service is needed for any reported result.

## Results

Test macro-F1, fairness gap and training cost. "Full" is all 1,932 test bloggers with their whole blogs; "500 excerpts" is the LLM's stratified sample of 500 test bloggers, one ~500-token excerpt each (`llm/data/llm_sample.csv`). Every run cost $0.

| Model | Test set | Age macro-F1 | Gender macro-F1 | Age gap (F − M) | Training |
|---|---|---|---|---|---|
| Majority class | Full | 0.200 | 0.333 | | none |
| Naive Bayes, counts | Full | 0.592 | 0.687 | +0.043 | < 1 s, laptop |
| Naive Bayes, TF-IDF | Full | 0.618 | 0.705 | +0.031 | < 1 s, laptop |
| Logistic regression, TF-IDF, balanced | Full | 0.794 | 0.833 | +0.032 | 29 s, laptop |
| Logistic regression, TF-IDF, balanced | 500 excerpts | 0.700 | 0.792 | +0.032 | (same model) |
| Llama 3.1 8B, zero-shot | 500 excerpts | 0.288 | 0.661 | +0.023 | none |
| Llama 3.1 8B, five-shot | 500 excerpts | 0.596 | 0.836 | +0.164 | none |
| DistilBERT (class-weighted for age) | Full | 0.794 | 0.850 | +0.042 | 33 min, T4 GPU |

Where each row comes from, and how to reproduce it:

- **Linear models:** `linear_models/results/<model>/metrics.json`. Run `linear_models/model.ipynb` top to bottom.
- **LLM:** `llm/results/llama3.1-8b/metrics.json`. Run `llm/run_colab.ipynb` on Colab, or the commands in `llm/README.md`; `python -m llm.evaluate_llm` rescores the saved replies without a GPU.
- **DistilBERT:** `distilbert/results/<run>/metrics.json`. Run `distilbert/run_colab.ipynb` on Colab, or `train.py` as described in `distilbert/README.md`.

Every model uses fixed seeds (42), so a rerun gives the same numbers (DistilBERT up to small GPU nondeterminism).
