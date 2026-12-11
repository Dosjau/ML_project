# Transformer models and analysis

| Notebook | Purpose |
|---|---|
| `main_jupyter.ipynb` | Main inference notebook (the current one) |
| `NB_vibe_coded_analysis_script.ipynb` | Comparative analysis; writes `statistics/` and `figures/` |
| `old_main_jupyter.ipynb` | Earlier version of `main_jupyter.ipynb`, kept for reference |

## Inference (`main_jupyter.ipynb`)

Needs a GPU (CUDA, or `device="mps"` on a Mac). All packages are in the root `requirements.txt`.

- Re-trains Naive Bayes (same code as `naive_bayes/main.py`).
- Downloads [`distilbert-base-uncased-finetuned-sst-2-english`](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english) to `models/` and predicts the test set (fp16, truncation at 512 tokens). Word and BERT-token lengths are also recorded.
- Downloads [`AnkitAI/Sensible-ModernBERT-Sentiment-Analysis`](https://huggingface.co/AnkitAI/Sensible-ModernBERT-Sentiment-Analysis) and predicts with truncation at 2048 tokens. The download cell is commented out once the model is in `models/`.
- Saves intermediate CSVs (`with_bert_preds`, `with_bert_and_naive.csv`) and finally `all_models_checkpoint.csv`.

Model revisions are pinned in `models/<name>/revision.txt`. `models/` is git-ignored.

## Analysis (`NB_vibe_coded_analysis_script.ipynb`)

CPU only; also needs `matplotlib` and `scipy`. Run it from a directory containing `all_models_checkpoint.csv` (a copy is in `statistics/`). It writes to `figures/` and `statistics/` under the working directory.

Sections: overall metrics and confusion matrices; shared errors and correctness patterns; accuracy by word/token length and at the 512/1024/2048 limits; ModernBERT fixes and regressions versus DistilBERT; per-class accuracy; model agreement and majority-vote ensemble; McNemar tests, Wilson and bootstrap intervals; truncation coverage; and a worksheet (`shared_error_annotation.csv`) for manually labelling the shared errors.

Caveat (stated in the notebook too): token lengths come from the DistilBERT tokenizer, so ModernBERT coverage is approximate, and comparing two different models cannot by itself isolate the effect of context length.
