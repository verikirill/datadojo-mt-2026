"""Последовательно качает A-кандидатов на ночь. Резюмится при обрыве."""
import os
from huggingface_hub import snapshot_download

TOKEN = os.environ.get("HF_TOKEN")
JOBS = [
    ("Qwen/Qwen2.5-14B-Instruct", "gamble_qwen14/weights", "unsloth/Qwen2.5-14B-Instruct-bnb-4bit"),
    ("Qwen/Qwen2.5-7B-Instruct", "gamble_qwen7/weights", "unsloth/Qwen2.5-7B-Instruct-bnb-4bit"),
    ("google/gemma-3-4b-it", "gamble_g3_4b/weights", "google/gemma-3-4b-it"),
]
for _, out, repo in JOBS:
    print(f"=== {repo} -> {out} ===", flush=True)
    try:
        snapshot_download(repo, local_dir=out, token=TOKEN)
        print(f"OK {repo}", flush=True)
    except Exception as e:
        print(f"FAIL {repo}: {e}", flush=True)
print("ALL DONE", flush=True)
