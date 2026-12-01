#!/usr/bin/env python3
"""hf_verify.py — HuggingFace-Token-Verifikation (WP-025 Stufe 0).

Liest HUGGINGFACE_API_KEY aus der Root-.env und ruft /api/whoami-v2 auf.
Gibt NUR nicht-sensible Felder aus (name, type, token_role, displayName).
Der Token selbst wird niemals gedruckt, nie in Dateien geschrieben.

Usage:
    python3 hf_verify.py [optionaler Pfad zur .env]

Default-Anker: parents[3] dieses Skripts = Tiefpassfilter-verschiedener-Ordnung/
→ .env liegt eine Ebene darüber (Monorepo-Root).
"""
from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

DEFAULT_ENV = Path(__file__).resolve().parents[3].parent / ".env"
WHOAMI_URL = "https://huggingface.co/api/whoami-v2"


def read_token(env_path: Path) -> str:
    if not env_path.is_file():
        raise SystemExit(f"FEHLER: .env nicht gefunden: {env_path}")
    for line in env_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if line.startswith("HUGGINGFACE_API_KEY="):
            token = line.split("=", 1)[1].strip().strip('"').strip("'")
            if not token:
                raise SystemExit("FEHLER: HUGGINGFACE_API_KEY ist leer.")
            return token
    raise SystemExit("FEHLER: HUGGINGFACE_API_KEY nicht in .env gefunden.")


def whoami(token: str) -> dict:
    req = urllib.request.Request(
        WHOAMI_URL, headers={"Authorization": f"Bearer {token}"}
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        # Fehlermeldung der API kann Echo-Details enthalten — nur Code ausgeben.
        raise SystemExit(f"FEHLER: HTTP {exc.code} von whoami-v2 (Token ungültig?)") from exc
    except urllib.error.URLError as exc:
        raise SystemExit(f"FEHLER: Netzwerk: {exc.reason}") from exc


def main() -> None:
    env_path = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else DEFAULT_ENV
    token = read_token(env_path)
    data = whoami(token)

    token_info = (data.get("auth") or {}).get("accessToken") or {}
    print(f"env:            {env_path}")
    print(f"env_fingerprint: {token[:3]}*** (nur Prefix-Prüfung)")
    print(f"name:           {data.get('name')}")
    print(f"type:           {data.get('type')}")
    print(f"token_role:     {token_info.get('role')}")
    print(f"token_displayName: {token_info.get('displayName')}")


if __name__ == "__main__":
    main()
