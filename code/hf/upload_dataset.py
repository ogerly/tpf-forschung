#!/usr/bin/env python3
"""upload_dataset.py — Upload des Dataset-Slice v1 (WP-025 Stufe 3, private-first).

Erstellt das private Dataset-Repo (exist_ok) und lädt dataset_repo/ hoch.
Token: ausschließlich aus Root-.env (HUGGINGFACE_API_KEY) — wird nie ausgegeben.
Public-Gate = separater Nutzer-Beschluss (wie beim Space).

Usage: python3 upload_dataset.py [--public]
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

TOOL_DIR = Path(__file__).resolve().parent
DEFAULT_ENV = TOOL_DIR.parents[2].parent / ".env"
DATASET_DIR = TOOL_DIR / "dataset_repo"
REPO_ID = "ogerl/tpf-trainingsdaten-v1"


def read_token(env_path: Path) -> str:
    for line in env_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.strip().startswith("HUGGINGFACE_API_KEY="):
            token = line.split("=", 1)[1].strip().strip('"').strip("'")
            if token:
                return token
    raise SystemExit("FEHLER: HUGGINGFACE_API_KEY fehlt/leer in .env")


def main() -> None:
    private = "--public" not in sys.argv
    from huggingface_hub import HfApi

    token = read_token(DEFAULT_ENV)
    os.environ["HF_TOKEN"] = token
    api = HfApi(token=token)

    who = api.whoami()
    print(f"Account: {who.get('name')} — Upload dataset als private={private}")
    api.create_repo(repo_id=REPO_ID, repo_type="dataset", private=private, exist_ok=True)
    url = api.upload_folder(folder_path=str(DATASET_DIR), repo_id=REPO_ID, repo_type="dataset",
                            commit_message="TPF Trainingsdaten v1.0 Slice (Freeze v1.0, WP-025 Stufe 3)")
    print(f"Fertig: {url}")
    print("Sichtbarkeit:", "PRIVATE (Public-Gate offen)" if private else "ÖFFENTLICH")


if __name__ == "__main__":
    main()
