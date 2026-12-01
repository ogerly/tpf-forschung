#!/usr/bin/env python3
"""upload_model.py — Upload des M4-Erstmodell-Freeze (WP-025 Stufe 2, private-first).

Kopiert out/m4_model/* (joblib + onnx + features + freeze-JSON + infer) in model_repo/
(SHA-Abgleich gegen m4_freeze.json) und lädt nach ogerl/tpf-erstmodell-v1.
Token: ausschließlich Root-.env. Public-Gate = separater Nutzer-Beschluss.

Usage: python3 upload_model.py [--public]
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

TOOL_DIR = Path(__file__).resolve().parent
TPF_ROOT = TOOL_DIR.parents[2]
DEFAULT_ENV = TOOL_DIR.parents[2].parent / ".env"
SRC = TPF_ROOT / "out" / "m4_model"
DST = TOOL_DIR / "model_repo"
REPO_ID = "ogerl/tpf-erstmodell-v1"


def main() -> None:
    private = "--public" not in sys.argv
    freeze = json.loads((SRC / "m4_freeze.json").read_text(encoding="utf-8"))

    # SHA-Abgleich: jede Datei gegen m4_freeze.json — was hochgeht, ist das Freeze
    for key, meta in freeze["artifacts"].items():
        dst_p = DST / Path(meta["path"]).name
        dst_p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(SRC / Path(meta["path"]).name, dst_p)
        h = hashlib.sha256(dst_p.read_bytes()).hexdigest()
        if h != meta["sha256"]:
            raise SystemExit(f"ABBRUCH: SHA-Abweichung bei {key}: {h[:12]}… != {meta['sha256'][:12]}…")
        print(f"  SHA OK  {Path(meta['path']).name}")

    from huggingface_hub import HfApi
    token = [l.split("=", 1)[1].strip().strip('"').strip("'")
             for l in DEFAULT_ENV.read_text(encoding="utf-8", errors="replace").splitlines()
             if l.strip().startswith("HUGGINGFACE_API_KEY=")][0]
    os.environ["HF_TOKEN"] = token
    api = HfApi(token=token)
    print(f"Account: {api.whoami().get('name')} — Upload model als private={private}")
    api.create_repo(repo_id=REPO_ID, repo_type="model", private=private, exist_ok=True)
    url = api.upload_folder(folder_path=str(DST), repo_id=REPO_ID, repo_type="model",
                            commit_message="M4 Erstmodell v1.0 (Freeze v1.0 af72229d…, WP-024/025 Stufe 2)")
    print(f"Fertig: {url}")
    print("Sichtbarkeit:", "PRIVATE (Public-Gate offen)" if private else "ÖFFENTLICH")


if __name__ == "__main__":
    main()
