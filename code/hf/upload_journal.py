#!/usr/bin/env python3
"""upload_journal.py — Upload des STATIC-Space `ogerl/tpf-forschungstagebuch` (WP-030).

Public-Gate: NUTZER 2026-11-27 („im huggingface space … mit veröffentlichen, als
begleitender forschungsbericht") — deshalb hier immer öffentlich.
Token: ausschließlich Root-.env (HUGGINGFACE_API_KEY) — wird nie ausgegeben.

Usage: WORKING/TOOLS/.venv/bin/python WORKING/TOOLS/hf/upload_journal.py
"""
from __future__ import annotations

import os
from pathlib import Path

TOOL_DIR = Path(__file__).resolve().parent
DEFAULT_ENV = TOOL_DIR.parents[2].parent / ".env"
SPACE_DIR = TOOL_DIR / "space_tagebuch"
REPO_ID = "ogerl/tpf-forschungstagebuch"


def read_token(env_path: Path) -> str:
    if not env_path.is_file():
        raise SystemExit(f"FEHLER: .env nicht gefunden: {env_path}")
    for line in env_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.strip().startswith("HUGGINGFACE_API_KEY="):
            token = line.split("=", 1)[1].strip().strip('"').strip("'")
            if token:
                return token
    raise SystemExit("FEHLER: HUGGINGFACE_API_KEY leer/nicht gefunden.")


def main() -> None:
    from huggingface_hub import HfApi

    token = read_token(DEFAULT_ENV)
    os.environ["HF_TOKEN"] = token
    api = HfApi(token=token)
    who = api.whoami()
    print(f"Account: {who.get('name')} — Space {REPO_ID} (ÖFFENTLICH, Nutzer-Gate 2026-11-27)")
    api.create_repo(repo_id=REPO_ID, repo_type="space", space_sdk="static",
                    private=False, exist_ok=True)
    url = api.upload_folder(folder_path=str(SPACE_DIR), repo_id=REPO_ID, repo_type="space",
                            commit_message="Forschungstagebuch: Stand 2026-11-27 (WP-030)")
    print(f"Fertig: {url}")


if __name__ == "__main__":
    main()
