#!/usr/bin/env python3
"""build_dataset_v2.py — Dataset-Slice v2: Viewer-kompatible Struktur (WP-027 R2, Nutzer 2026-11-25).

Problem (WP-027): Der HF-Viewer bündelt alle .json-Dateien in eine Auto-Config →
Schema-Inférence scheitert (8 heterogene Report-Dokumente, gemischte Typen).

Lösung (R2, lokal verifiziert): Parquet-Modul gewinnt die Modulwahl (3 Parquet > 2 JSON) →
Viewer zeigt die ECHTEN Trainingsdaten (Feature-Tabellen 1h/4h/1d); die JSON-Dateien
werden vom Viewer nicht geladen.

Ziel-Layout dataset_repo_v2/ (Upload-Fordner, v1 bleibt als Record erhalten):
  README.md                      — aktualisierte Dataset-Karte
  manifest.json                  — v2-SHA-Manifest (alle Dateien außer sich selbst)
  documents.json                 — die 8 Original-Reports/META-JSONs als einheitliche
                                   Dokument-Tabelle {kind, path, sha256, payload(JSON-String)}
  data/btc_ohlc_1h_4h_1d.npz     — UNVERÄNDERT (SHA-geprüft gegen v1-Manifest)
  data/btc_tf_features_1h_4h_1d.npz — UNVERÄNDERT (SHA-geprüft gegen v1-Manifest)
  data/features_{1h,4h,1d}.parquet  — NEU: time + OHLC + 43 kanonische M2-Features
                                      (1 Zeile = 1 abgeschlossene Kerze)

Disziplin: Freeze-SHA (P-1), keine Secrets, Determinismus (keine Zeitstempel im Build).
Usage: /tmp/opencode/venv-ds/bin/python build_dataset_v2.py
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

TOOL_DIR = Path(__file__).resolve().parent
V1_DIR = TOOL_DIR / "dataset_repo"          # v1-Record (UNVERÄNDERT)
V2_DIR = TOOL_DIR / "dataset_repo_v2"       # NEUES Upload-Fordner
TFS = ["1h", "4h", "1d"]
NOW = "2026-11-25"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    # ---------------------------------------------------------------- v1-Manifest laden
    v1_manifest = json.loads((V1_DIR / "manifest_slice.json").read_text(encoding="utf-8"))
    v1_files: dict = v1_manifest["files"]
    print(f"v1-Manifest: {len(v1_files)} Dateien, Slice: {v1_manifest['slice']}")

    # ---------------------------------------------------------------- 1. NPZ kopieren + SHA-Prüfung
    V2_DIR.mkdir(parents=True, exist_ok=True)
    (V2_DIR / "data").mkdir(exist_ok=True)
    npz_files = ["data/btc_ohlc_1h_4h_1d.npz", "data/btc_tf_features_1h_4h_1d.npz"]
    for rel in npz_files:
        src, dst = V1_DIR / rel, V2_DIR / rel
        shutil.copy2(src, dst)
        h = sha256(dst)
        expect = v1_files[rel]["sha256"]
        status = "OK" if h == expect else "MISMATCH"
        print(f"  {rel}: SHA {h[:12]}… {status} (v1-Manifest: {expect[:12]}…)")
        if h != expect:
            raise SystemExit("ABBRUCH: NPZ-SHA ≠ v1-Manifest (Freeze-Disziplin, P-1)")

    # ---------------------------------------------------------------- 2. Parquet-Tabellen bauen
    with np.load(V1_DIR / "data/btc_ohlc_1h_4h_1d.npz") as o:
        ohlc = {tf: {c: o[f"{tf}_{c}"].copy() for c in ["open", "high", "low", "close", "volume"]}
                for tf in TFS}
    with np.load(V1_DIR / "data/btc_tf_features_1h_4h_1d.npz") as z:
        feat = {tf: {"times": z[f"{tf}_times"].copy(),
                     "X": z[f"{tf}_X"].copy(),
                     "cols": json.loads(z[f"{tf}_cols"][()]) if isinstance(z[f"{tf}_cols"], np.ndarray) and z[f"{tf}_cols"].ndim == 0 else json.loads(str(z[f"{tf}_cols"]))}
                for tf in TFS}

    parquet_meta = {}
    for tf in TFS:
        times, X, cols = feat[tf]["times"], feat[tf]["X"], feat[tf]["cols"]
        if X.shape[1] != len(cols):
            raise SystemExit(f"ABBRUCH: {tf} Spalten-Mismatch {X.shape[1]} != {len(cols)}")
        # Alignment: Feature-Zeiten müssen exakt OHLC-Zeiten sein (1:1, gleiche Reihenfolge)
        ohlc_times = np.load(V1_DIR / "data/btc_ohlc_1h_4h_1d.npz")[f"{tf}_times"]
        idx = np.searchsorted(ohlc_times, times)
        if not np.all(idx < len(ohlc_times)) or not np.array_equal(ohlc_times[idx], times):
            raise SystemExit(f"ABBRUCH: {tf} Feature-Zeiten nicht 1:1 in OHLC-Zeiten enthalten")
        # TF-unabhängige Spaltennamen (Long-Format mit Spalte "tf"): alle 3 Dateien haben
        # identisches Schema → der Viewer/Builder kann sie zu EINEM Split casten (Test 2026-11-25)
        cols_n = [c.split(".", 1)[1] if "." in c else c for c in cols]
        table = pa.table({
            "tf": pa.array([tf] * times.shape[0], type=pa.string()),
            "time": pa.array(times, type=pa.int64()),
            "open": pa.array(ohlc[tf]["open"][idx], type=pa.float32()),
            "high": pa.array(ohlc[tf]["high"][idx], type=pa.float32()),
            "low": pa.array(ohlc[tf]["low"][idx], type=pa.float32()),
            "close": pa.array(ohlc[tf]["close"][idx], type=pa.float32()),
            "volume": pa.array(ohlc[tf]["volume"][idx], type=pa.float32()),
            **{c: pa.array(X[:, i], type=pa.float32()) for i, c in enumerate(cols_n)},
        })
        out = V2_DIR / f"data/features_{tf}.parquet"
        pq.write_table(table, out, compression="zstd")
        size_mb = out.stat().st_size / 1e6
        n_nan = int(sum(table[c].null_count for c in table.column_names))
        parquet_meta[tf] = {"rows": int(times.shape[0]), "features": len(cols),
                            "cols": cols, "size_mb": round(size_mb, 2), "nan": n_nan}
        print(f"  features_{tf}.parquet: {times.shape[0]:>6} Zeilen × {len(cols)+6} Spalten "
              f"({size_mb:.1f} MB, NaNs={n_nan})")

    # ---------------------------------------------------------------- 3. documents.json (8 Original-Dokumente)
    doc_specs = [
        ("manifest", "manifests/FREEZE.json"),
        ("manifest", "manifests/klines_manifest_btc_1m_full.json"),
        ("manifest", "manifests/klines_manifest_btc_9tf.json"),
        ("manifest", "manifests/m2_report.json"),
        ("manifest", "manifests/column_names.json"),
        ("label_report", "labels/phase_c_label_report.json"),
        ("label_registry", "labels/testfamily_registry.json"),
        ("slice_manifest_v1", "manifest_slice.json"),
    ]
    documents = []
    for kind, rel in doc_specs:
        p = V1_DIR / rel
        raw = p.read_bytes()
        payload = json.loads(raw.decode("utf-8"))  # gültiges JSON sicherstellen
        sha = v1_files[rel]["sha256"] if rel in v1_files else hashlib.sha256(raw).hexdigest()
        if rel in v1_files:
            assert sha == hashlib.sha256(raw).hexdigest(), f"SHA-Mismatch {rel}"
        documents.append({
            "kind": kind,
            "path": rel,
            "sha256": sha,
            "payload": json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
        })
    # SHA-Kontrolle: payload round-trip = identisches Objekt, Original-SHA verzeichnet
    for d in documents:
        back = json.loads(d["payload"])
        assert json.dumps(back, ensure_ascii=False, separators=(",", ":")) == d["payload"], d["path"]
    (V2_DIR / "documents.json").write_text(
        json.dumps(documents, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"  documents.json: {len(documents)} Dokumente (payload = Original-JSON als String)")

    # ---------------------------------------------------------------- 4. manifest.json (v2-SHA-Manifest)
    manifest = {
        "slice": "v2 (Showcase: 1h/4h/1d — Viewer-kompatible Struktur, WP-027 R2)",
        "origin": "TPF Freeze v1.0 (af72229d060e…), Git 78b5453285dc…",
        "supersedes": "v1 (2026-11-23, Commit d32fd1c6) — Inhalt unverändert, Struktur viewer-kompatibel",
        "built": NOW,
        "disclaimer": "Forschungsdaten (I-7): kein Handelssignal. OOS-Disziplin D-21: OOS 2025/26 verbraucht.",
        "viewer_note": "Data-Studio-Vorschau = die 3 Parquet-Feature-Tabellen (1h/4h/1d). "
                       "JSON-Dateien = Manifest/Dokumente (vom Viewer nicht geladen).",
        "files": {},
    }
    for rel in ["data/btc_ohlc_1h_4h_1d.npz", "data/btc_tf_features_1h_4h_1d.npz",
                "data/features_1h.parquet", "data/features_4h.parquet", "data/features_1d.parquet",
                "documents.json", "README.md"]:
        p = V2_DIR / rel
        if p.exists():
            manifest["files"][rel] = {"sha256": sha256(p), "bytes": p.stat().st_size}
    # README wird NACH dem Manifest geschrieben (reihenfolgeunabhängig: Manifest trägt SHA,
    # README trägt KEINE eigene SHA) — deshalb hier Platzhalterfrei:
    (V2_DIR / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"  manifest.json: {len(manifest['files'])} Dateien signiert")

    # ---------------------------------------------------------------- 5. Roundtrip-Verifikation (Parquet vs NPZ)
    import pandas as pd
    for tf in TFS:
        t = pq.read_table(V2_DIR / f"data/features_{tf}.parquet")
        df = t.to_pandas()
        X = feat[tf]["X"]
        cols_n = [c.split(".", 1)[1] if "." in c else c for c in feat[tf]["cols"]]
        maxdiff = max(abs(df[c].values - X[:, i]).max() for i, c in enumerate(cols_n))
        assert maxdiff == 0.0, f"{tf}: Roundtrip-Differenz {maxdiff}"
        assert df["time"].tolist() == feat[tf]["times"].tolist()
        assert (df["tf"] == tf).all(), f"{tf}: tf-Spalte inkonsistent"
        print(f"  Roundtrip {tf}: bit-exakt ✅ (maxdiff = 0.0, tf-Spalte OK)")

    total_mb = sum(f.stat().st_size for f in V2_DIR.rglob("*") if f.is_file()) / 1e6
    print(f"\nDATASET v2 FERTIG: {V2_DIR} ({total_mb:.1f} MB gesamt)")
    if total_mb > 50:
        print("⚠ WH-002 v1.1-Limite (~50 MB) überschritten — prüfen!")


if __name__ == "__main__":
    main()
