# IMDB Sentiment — Accuracy and Failure Modes

Final project in ECE4450J Introduction to Machine Learning. Compares three sentiment classifiers on the 25 000-review IMDB test set and analyses where and why they fail, with a focus on review length versus model context window.

| Model | Type | Context | Test accuracy |
|---|---|---|---|
| Naive baseline | Majority class | – | 50 % |
| Naive Bayes | Trained here (1–3-gram, `MultinomialNB(alpha=0.3)`) | Whole review | 87.6 % |
| DistilBERT | Pretrained on SST-2, no fine-tuning | 512 tokens | 89.1 % |
| ModernBERT | Pretrained sentiment model, no fine-tuning | 2048 tokens | **92.5 %** |

Key findings: all pairwise differences are significant (McNemar, Bonferroni-corrected). 14 % of reviews exceed 512 tokens, and DistilBERT loses about 7.6 percentage points on these, while Naive Bayes is unaffected. 718 reviews (2.9 %) are misclassified by all three models.

## Layout

    naive_bayes/     main.py: data loading, cleaning, split, baseline, Naive Bayes + requirements.txt
    mads_bert/       Notebooks: transformer inference and the full comparative analysis (see its README)
    statistics/      CSV output of the analysis: metrics, significance tests, error subsets (~118 MB)
    figures/         PDF plots produced by the analysis notebook

## Pipeline

1. `naive_bayes/main.py` — data prep and Naive Bayes training (details below).
2. `mads_bert/main_jupyter.ipynb` — runs Naive Bayes, DistilBERT and ModernBERT on the test set (GPU) and saves `all_models_checkpoint.csv`.
3. `mads_bert/NB_vibe_coded_analysis_script.ipynb` — reads that CSV (no GPU needed) and writes everything in `statistics/` and `figures/`.

## Naive Bayes

Developed with Python 3.13. From the project root:

    python -m pip install -r naive_bayes/requirements.txt
    python naive_bayes/main.py

The dataset ([stanfordnlp/imdb](https://huggingface.co/datasets/stanfordnlp/imdb)) is downloaded from Hugging Face automatically, so an internet connection is required.

`main.py` does the following, in order:
1. Loads the official train and test splits
2. Prints the class balance, average review length and number of duplicates
3. Removes duplicates and test reviews from the training data
4. Splits 20 % of the training data into a validation set (stratified, `RANDOM_STATE = 18`)
5. Builds the naive baseline and trains Naive Bayes on train + validation

`test_model_parameters()` (commented out by default) shows how Multinomial and Bernoulli Naive Bayes were compared for different alpha values. Finer alpha values and n-gram ranges were tested by editing this function by hand.

Final settings: `CountVectorizer(ngram_range=(1, 3), binary=True)` and `MultinomialNB(alpha=0.3)`.

## Transformers and analysis

See [`mads_bert/README.md`](mads_bert/README.md).
