#!/usr/bin/env python3
"""upload_space.py — Upload des Space „tpf-zustands-explorer" (WP-025 Stufe 1, NUTZER-GATE).

Läuft NUR auf explizite Nutzer-Freigabe (lokale Vorschau abgenickt).
Erstellt das private Space-Repo (exist_ok) und lädt den Ordner hoch.
Token: ausschließlich aus Root-.env (HUGGINGFACE_API_KEY) — wird nie ausgegeben.

WICHTIG (2026-11-23): Gradio-Spaces auf cpu-basic sind PRO-pflichtig (HTTP 402) —
deshalb Upload als STATIC Space (sdk: static, index.html). Die Gradio-Variante
liegt als PRO-Option unter WORKING/TOOLS/hf/space/.

Usage: python3 upload_space.py [--public]
  (ohne Flag: private=True — Default, P-1-konform; --public NUR nach Nutzer-Gate)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

TOOL_DIR = Path(__file__).resolve().parent
DEFAULT_ENV = TOOL_DIR.parents[2].parent / ".env"
SPACE_DIR = TOOL_DIR / "space_static"          # static-Variante (frei); Gradio = PRO-Option
REPO_ID = "ogerl/tpf-zustands-explorer"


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
    private = "--public" not in sys.argv
    from huggingface_hub import HfApi  # Import erst im Lauf (venvabhängig)

    token = read_token(DEFAULT_ENV)
    os.environ["HF_TOKEN"] = token  # nur für diesen Prozess
    api = HfApi(token=token)

    who = api.whoami()
    print(f"Account: {who.get('name')} (type: {who.get('type')}) — Upload als private={private}")

    api.create_repo(repo_id=REPO_ID, repo_type="space", space_sdk="static",
                    private=private, exist_ok=True)
    url = api.upload_folder(folder_path=str(SPACE_DIR), repo_id=REPO_ID, repo_type="space",
                            commit_message="Stufe 1: TPF Zustands-Explorer (Freeze v1.0, WP-025)")
    print(f"Fertig: {url}")
    print("Sichtbarkeit:", "PRIVATE (Public-Gate offen)" if private else "ÖFFENTLICH")


if __name__ == "__main__":
    main()
