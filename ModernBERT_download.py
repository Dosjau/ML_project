from huggingface_hub import snapshot_download
from pathlib import Path
repo = "AnkitAI/Sensible-ModernBERT-Sentiment-Analysis"
path = "models/modernbert-sentiment"

revision = "df8a40e2ea5911d7c8d52cced4ad60048ae63490"

snapshot_download(
    repo_id=repo,
    revision=revision,
    local_dir=path
)

Path(f"{path}/revision.txt").write_text(revision)

print("Model revision:", revision)