#!/usr/bin/env python3
"""build_dataset_slice.py — Dataset-Slice v1 für HF-Dataset-Repo (WP-025 Stufe 3).

Umfang (Bewusst KLEIN = „Showcase-Slice"; Voll-Freeze ~15 GB → späteres Nutzer-Gate):
  data/       btc_ohlc.npz + btc_tf_features.npz (1h/4h/1d, aus dem SHA-verifizierten Space-Bundle)
  labels/     Phase-C-Label-Report + Testfamilien-Registry (kanonische Labels)
  manifests/  FREEZE.json + Klines-/M2-Manifeste + column_names.json
Alle kopierten Freeze-Artefakte werden VOR dem Kopieren SHA-geprüft (P-1-Disziplin).

Usage: python3 build_dataset_slice.py
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

TOOL_DIR = Path(__file__).resolve().parent
TPF = TOOL_DIR.parents[2]
DEST = TOOL_DIR / "dataset_repo"
FREEZE = TPF / "data" / "freeze" / "v1.0" / "FREEZE.json"

COPIES = [  # (Quelle rel. TPF-Root, Ziel, Freeze-Pfad für SHA-Check oder None)
    ("WORKING/TOOLS/hf/space/data/btc_ohlc.npz", "data/btc_ohlc_1h_4h_1d.npz", None),          # Space-Bundle (Inputs bereits SHA-geprüft)
    ("WORKING/TOOLS/hf/space/data/btc_tf_features.npz", "data/btc_tf_features_1h_4h_1d.npz", None),
    ("out/phase_c/phase_c_label_report.json", "labels/phase_c_label_report.json", "out/phase_c/phase_c_label_report.json"),
    ("out/phase_c/testfamily_registry.json", "labels/testfamily_registry.json", "out/phase_c/testfamily_registry.json"),
    ("out/m2/column_names.json", "manifests/column_names.json", "out/m2/column_names.json"),
    ("out/m2/m2_report.json", "manifests/m2_report.json", "out/m2/m2_report.json"),
    ("data/freeze/v1.0/FREEZE.json", "manifests/FREEZE.json", None),           # das Freeze selbst (Referenz)
    ("data/manifest.json", "manifests/klines_manifest_btc_9tf.json", "data/manifest.json"),
    ("data/klines/BTCUSDT_1m_full_manifest.json", "manifests/klines_manifest_btc_1m_full.json", "data/klines/BTCUSDT_1m_full_manifest.json"),
]


def main() -> None:
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    expected = {a["path"]: a["sha256"] for a in freeze["artifacts"]}

    for src, dst, freeze_path in COPIES:
        src_p, dst_p = TPF / src, DEST / dst
        dst_p.parent.mkdir(parents=True, exist_ok=True)
        if freeze_path:
            h = hashlib.sha256(src_p.read_bytes()).hexdigest()
            if expected.get(freeze_path) != h:
                raise SystemExit(f"ABBRUCH: SHA-Abweichung {src} ({h[:12]}… ≠ {expected.get(freeze_path,'—')[:12]}…)")
            print(f"  SHA OK  {src}")
        shutil.copy2(src_p, dst_p)

    # Daten-Manifest für das Slice (eigene SHAs + Herkunft)
    files = {}
    for p in sorted(DEST.rglob("*")):
        if p.is_file() and p.name != "manifest_slice.json":
            files[str(p.relative_to(DEST))] = {
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                "bytes": p.stat().st_size,
            }
    (DEST / "manifest_slice.json").write_text(json.dumps({
        "slice": "v1 (Showcase: 1h/4h/1d Kerzen-Aggregate + kanonische M2-Features + Phase-C-Labels + Manifeste)",
        "origin": f"TPF Freeze v1.0 ({freeze['freeze_sha256'][:12]}…), Git {freeze['git_commit'][:12]}…",
        "built_utc": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "disclaimer": "Forschungsdaten (I-7): kein Handelssignal. OOS-Disziplin D-21: OOS 2025/26 verbraucht.",
        "files": files,
    }, indent=1, ensure_ascii=False), encoding="utf-8")

    total = sum(f["bytes"] for f in files.values())
    print(f"Slice fertig: {len(files)} Dateien, {total/1e6:.1f} MB → {DEST}")


if __name__ == "__main__":
    main()
