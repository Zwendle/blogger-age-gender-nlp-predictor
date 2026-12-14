# blogger-age-gender-nlp-predictor

CS4120 project: predicting blogger age group and gender from the Blog Authorship Corpus.

- `linear_models/`: Naive Bayes and logistic regression on bag-of-words and TF-IDF features (runs on a laptop CPU, no API key). See [linear_models/README.md](linear_models/README.md) for setup and how to reproduce.
- `distilbert/`: fine-tuned DistilBERT on 512-token chunks of each blogger's text (free Colab GPU, with Google Drive for storage). See [distilbert/README.md](distilbert/README.md) for setup and how to reproduce.
- `llm/`: zero-shot and five-shot LLM prompting (free open model on Colab, or the OpenAI API). See [llm/README.md](llm/README.md) for setup and how to reproduce.
