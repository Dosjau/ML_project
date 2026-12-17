from huggingface_hub import snapshot_download
from pathlib import Path

repo = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
path = "models/distilbert-sentiment"

revision = "714eb0fa89d2f80546fda750413ed43d93601a13" #the version useds

snapshot_download(
    repo_id=repo,
    revision=revision,
    local_dir=path
)

Path(f"{path}/revision.txt").write_text(revision)

print("Model revision:", revision)