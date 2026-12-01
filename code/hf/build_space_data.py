#!/usr/bin/env python3
"""build_space_data.py — Demo-Daten-Bundle für den HF-Space „tpf-zustands-explorer" (WP-025 Stufe 1).

Quelle: KANONISCHE Freeze-v1.0-Artefakte (WP-021, freeze_sha256 af72229d…):
  - data/klines/BTCUSDT_1m_full.npy   → OHLCV-Aggregate 1h / 4h / 1d (D-47-Voll-Klines)
  - out/m2/tf_features/{1h,4h,1d}.npy + _times.npy → kanonische M2-Zustandsvektoren je TF
  - out/m2/column_names.json          → kanonisches Feature-Schema

Regeln: P-1 (nicht-destruktiv — nur lesen, schreiben nur nach space/data/),
SHA-Verifikation JEDES Inputs gegen FREEZE.json VOR der Verwendung (Abbruch bei Abweichung).

Usage: python3 build_space_data.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

TOOL_DIR = Path(__file__).resolve().parent          # WORKING/TOOLS/hf/
TPF_ROOT = TOOL_DIR.parents[2]                      # Tiefpassfilter-verschiedener-Ordnung/
OUT_DIR = TOOL_DIR / "space" / "data"

FREEZE_JSON = TPF_ROOT / "data" / "freeze" / "v1.0" / "FREEZE.json"
COLUMN_NAMES = TPF_ROOT / "out" / "m2" / "column_names.json"

TF_MS = {"1h": 3_600_000, "4h": 14_400_000, "1d": 86_400_000}

USED_ARTIFACTS = [
    "data/klines/BTCUSDT_1m_full.npy",
    "out/m2/tf_features/1h.npy",
    "out/m2/tf_features/1h_times.npy",
    "out/m2/tf_features/4h.npy",
    "out/m2/tf_features/4h_times.npy",
    "out/m2/tf_features/1d.npy",
    "out/m2/tf_features/1d_times.npy",
    "out/m2/column_names.json",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_freeze() -> dict:
    """SHA jedes genutzten Artefakts gegen FREEZE.json prüfen. Abbruch bei Abweichung."""
    freeze = json.loads(FREEZE_JSON.read_text(encoding="utf-8"))
    expected = {a["path"]: a["sha256"] for a in freeze["artifacts"]}
    verified = {}
    for rel in USED_ARTIFACTS:
        want = expected.get(rel)
        if want is None:
            raise SystemExit(f"ABBRUCH: {rel} fehlt in FREEZE.json (nicht kanonisch).")
        got = sha256_file(TPF_ROOT / rel)
        if got != want:
            raise SystemExit(f"ABBRUCH: SHA-Abweichung bei {rel}: {got} != {want}")
        verified[rel] = got
        print(f"  SHA OK  {rel}  {got[:12]}…")
    return {"freeze_sha256": freeze["freeze_sha256"], "git_commit": freeze["git_commit"],
            "artifacts": verified}


def aggregate_1m(path: Path, bucket_ms: int) -> dict:
    """1m-Voll-Klines → OHLCV-Bucket-Aggregate (pure NumPy, UTC-bucket-aligned)."""
    raw = np.load(path)  # 4.865.324 × 11: open_time, open, high, low, close, volume, close_time, …
    t = raw[:, 0].astype(np.int64)
    assert np.all(np.diff(t) >= 0), "1m-Klines nicht zeitlich sortiert?"

    bucket = (t // bucket_ms).astype(np.int64)
    uniq, first_idx = np.unique(bucket, return_index=True)
    last_idx = np.r_[first_idx[1:] - 1, len(t) - 1]  # Gruppen sind konsekutiv (Zeiten sortiert)

    o = raw[first_idx, 1]
    c = raw[last_idx, 4]
    h = np.maximum.reduceat(raw[:, 2], first_idx)
    l = np.minimum.reduceat(raw[:, 3], first_idx)
    v = np.add.reduceat(raw[:, 5], first_idx)

    return {
        "times": (uniq * bucket_ms).astype(np.int64),
        "open": o.astype(np.float32), "high": h.astype(np.float32),
        "low": l.astype(np.float32), "close": c.astype(np.float32),
        "volume": v.astype(np.float32),
    }


def main() -> None:
    print(f"[1/4] Freeze-Verifikation ({len(USED_ARTIFACTS)} Artefakte)…")
    meta = verify_freeze()

    print("[2/4] Kerzen-Aggregate aus 1m-Voll-Klines (BTCUSDT)…")
    ohlc = {tf: aggregate_1m(TPF_ROOT / "data" / "klines" / "BTCUSDT_1m_full.npy", ms)
            for tf, ms in TF_MS.items()}
    for tf, d in ohlc.items():
        print(f"  {tf}: {len(d['times'])} Kerzen  "
              f"({datetime.fromtimestamp(d['times'][0]/1000, tz=timezone.utc):%Y-%m-%d} → "
              f"{datetime.fromtimestamp(d['times'][-1]/1000, tz=timezone.utc):%Y-%m-%d})")

    print("[3/4] Kanonische M2-TF-Features (1h/4h/1d)…")
    cols_all = json.loads(COLUMN_NAMES.read_text(encoding="utf-8"))
    feats = {}
    for tf in TF_MS:
        X = np.load(TPF_ROOT / "out" / "m2" / "tf_features" / f"{tf}.npy").astype(np.float32)
        times = np.load(TPF_ROOT / "out" / "m2" / "tf_features" / f"{tf}_times.npy").astype(np.int64)
        cols = [c for c in cols_all if c.startswith(f"{tf}.")]
        assert X.shape == (len(times), len(cols)), f"Schema-Abweichung bei {tf}: {X.shape} vs {len(times)}×{len(cols)}"
        feats[tf] = {"times": times, "X": X, "cols": cols}
        print(f"  {tf}: {X.shape[0]} Zeilen × {X.shape[1]} Features")

    print("[4/4] Schreibe Bundle → space/data/ …")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_DIR / "btc_ohlc.npz",
                        **{f"{tf}_{k}": d[k] for tf, d in ohlc.items() for k in d})
    np.savez_compressed(
        OUT_DIR / "btc_tf_features.npz",
        **{f"{tf}_{name}": arr for tf, f in feats.items()
           for name, arr in (("times", f["times"]), ("X", f["X"]), ("cols", json.dumps(f["cols"])))})
    meta.update({
        "demo_build_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": "TPF Freeze v1.0 — data/freeze/v1.0/FREEZE.json",
        "symbol": "BTCUSDT",
        "features_def": "Kanonische M2-Zustandsvektoren (WH-001 §5.2): d_k=Abstand zu MA_k %, C=Verdichtung, v_k=Steigung, a_k=Beschleunigung, D_j_k=Fächer-Abstand",
        "candles_def": "OHLCV-Aggregate aus BTCUSDT_1m_full (D-47), UTC-bucket-aligned",
        "disclaimer": "Forschungs-Demo (I-7): kein Handelssignal, keine Anlageberatung. OOS-Disziplin: D-21 (OOS 2025/26 verbraucht).",
    })
    (OUT_DIR / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    sizes = {p.name: f"{p.stat().st_size/1e6:.1f} MB" for p in sorted(OUT_DIR.iterdir())}
    print("Bundle fertig:", json.dumps(sizes))


if __name__ == "__main__":
    sys.exit(main())
