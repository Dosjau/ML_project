# IMDb sentiment classification

Final project for ECE4450J Introduction to Machine Learning. We compare Naive Bayes, DistilBERT and ModernBERT on 25,000 IMDb test reviews. We study how accuracy changes with review length, how well confidence predicts correctness, and which types of reviews the models misclassify. We also evaluate ModernBERT after fine-tuning its classification head on IMDb.

**To reproduce the reported analysis**, set up one environment below and run the [three analysis notebooks](#run-the-analysis-from-saved-results). The repository includes the predictions and annotations, so this route needs no GPU, model downloads or API keys.

**To regenerate the predictions**, follow the [full training and inference workflow](#regenerate-the-predictions) after setup.

## Set up an environment

Run commands from the repository root, where this README is located. Choose either Conda or venv. The two environments use different Python and package versions.

### Option A — Conda (Linux)

[environment.yml](environment.yml) is the Linux environment export used for the project. It includes Python 3.10, Linux-specific packages and NVIDIA CUDA dependencies. On macOS or Windows, use the venv instructions instead.

```bash
conda env create -f environment.yml
conda activate ece4450j
```

### Option B — Python venv

[requirements.txt](requirements.txt) lists the pip dependencies. The analysis was tested with Python 3.14.7.

On macOS or Linux, create and activate the environment with

```bash
python3 -m venv venv
source venv/bin/activate
```

On Windows, use PowerShell

```powershell
py -m venv venv
.\venv\Scripts\Activate.ps1
```

Then install the dependencies in the active venv

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Start JupyterLab

With either environment active, run

```bash
python -m jupyterlab
```

Open each notebook from the repository root and use the Python kernel from the active environment. In a new terminal session, repeat the activation command before launching JupyterLab. You only need to create the environment once.

## Run the analysis from saved results

Run all cells from top to bottom in each notebook. The notebooks can run independently using the files included in the repository.

| Notebook | What it does | Figure output |
| --- | --- | --- |
| [experiment_1.ipynb](experiment_1.ipynb) | Compares accuracy by review length and sentiment. Review lengths use the DistilBERT tokenizer. | `figures/experiment_1/` |
| [experiment_2.ipynb](experiment_2.ipynb) | Measures calibration using reliability diagrams, expected calibration error and Brier scores. Compares error categories for Naive Bayes and ModernBERT using 900 annotated reviews. | `figures/experiment_2/` |
| [create_stats.ipynb](create_stats.ipynb) | Compares the three original models with fine-tuned ModernBERT across 15 review-length groups. | `real_figures/accuracy_token_length.pdf` |

The experiment notebooks create their figure directories automatically. Both cells in `create_stats.ipynb` write to the same PDF. Run the second cell last to keep the comparison using the selected checkpoint from the five-epoch run.

### Saved data

| File | Contents |
| --- | --- |
| [all_models_checkpoint.csv](all_models_checkpoint.csv) | Test reviews, labels, lengths, predictions and positive-class probabilities for the three original models. Both experiments read this file. |
| [review_assignments.csv](misclassification_review/review_assignments.csv) | Claude's error categories and explanations for 900 reviews. Experiment 2 matches each ID to the corresponding row in `all_models_checkpoint.csv`. Keep the original row order. |
| [preds_with_tuned_bert.csv](preds_with_tuned_bert.csv) | Test predictions after one epoch of ModernBERT head fine-tuning, used by the first cell of `create_stats.ipynb`. |
| [preds_with_tuned_bert_5epochs.csv](preds_with_tuned_bert_5epochs.csv) | Predictions from the best validation checkpoint in the five-epoch run, used by the second cell. Epoch four was selected in the reported run. |
| [First-epoch history](modernbert_sentiment_finetuning_history.csv) and [five-epoch history](modernbert_sentiment_finetuning_history_5epochs.csv) | Training and validation loss and accuracy. The second training notebook reads the first history file. |

## Regenerate the predictions

This workflow downloads the [IMDb dataset](https://huggingface.co/datasets/stanfordnlp/imdb) and model weights from Hugging Face. It requires internet access for the downloads. The inference cells use `device=0` and `torch.float16`. For the original GPU setup, use a CUDA-capable NVIDIA GPU and a CUDA-enabled PyTorch installation. Check CUDA availability in the active environment with

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

If this prints `False`, the saved-results analysis still works. Running inference on CPU requires changing the pipeline settings to `device=-1` and `dtype=torch.float32`.

**A full run overwrites the saved predictions, training histories and plots.** Use a separate working copy if you want to preserve the supplied results.

### 1. Download the original checkpoints

Run both scripts from the repository root in the active environment. They download fixed model revisions and record each revision in its local model directory under `models/`.

```bash
python DistilBERT_download.py
python ModernBERT_download.py
```

### 2. Run the notebooks in order

1. **[main_jupyter.ipynb](main_jupyter.ipynb)** loads IMDb, removes duplicate training reviews and train/test overlap, trains Naive Bayes and runs inference with the original transformers. Run through the cell that saves `all_models_checkpoint.csv` and the following GPU cleanup cell. **Stop before “RUNNING THE MODERNBERT WITH TRAINED HEAD”.** That section expects a checkpoint created in the next step and duplicates its inference. The notebook creates the intermediate files `with_bert_preds` and `with_bert_and_naive.csv` as it runs.
2. **[train_bert_first_epoch.ipynb](train_bert_first_epoch.ipynb)** freezes the ModernBERT encoder, trains the classification head for one epoch and saves the model to `models/modernbert-sentiment-imdb/`. Run both cells to save the training history and one-epoch predictions.
3. **[train_bert_4_epoch.ipynb](train_bert_4_epoch.ipynb)** loads the one-epoch model, reinitializes AdamW and trains for four more epochs. Run both cells to save the best validation checkpoint from this stage to `models/modernbert-sentiment-imdb-5epochs/` and generate its test predictions.
4. Run the [analysis notebooks](#run-the-analysis-from-saved-results) using the regenerated CSVs. Experiment 2 reuses the supplied annotations. It does not generate new annotations if the set of misclassified reviews changes.

### Reproducibility notes

- The training/validation split is stratified by sentiment, with 20% held out for validation and a random state of 18. The final Naive Bayes model uses all cleaned training reviews, binary unigram, bigram and trigram features, and `MultinomialNB(alpha=0.3)`.
- The transformer inference limits are 512 tokens for DistilBERT and 2,048 for ModernBERT. Each model uses its own tokenizer for inference.
- The fine-tuning notebooks set the PyTorch seed to 42. Results can vary across hardware and software environments.
