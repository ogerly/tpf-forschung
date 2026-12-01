#!/usr/bin/env python3
"""build_space_static.py v3 — Daten-Bundle für den STATIC Space „tpf-zustands-explorer" (WP-025 Stufe 1b + WP-034 EX-1/5).

NEU in v3 (WP-034): `lesart.json.gz` — Batch-Lesart-Feld des Erstmodells m4-v1.0 über die
Selektionshistorie (IN-SAMPLE, Kalibrierung) + Shadow-Predictions (live/OOS), gebaut von
`build_explorer_lesart.py` (OOS-Schonfenster 2025-01→2026-11 absichtlich unbefragt, D-21).
Platzhalter-Footnote für den Zielbild-Layer („Zustand + Lesart").

Ladezeit-Optimierung (Nutzer-Feedback 2026-11-23: „lädt recht lang, was man aber nicht sieht"):
  - EINE Datei je TF (`{tf}.bin.gz`): [times f64 | ftimes f64 | OHLCV 5×f32 | X int16] → gzip -9
  - X = Feature-Matrix int16 quantisiert je Spalte: step = (max−min)/65534,
    q = clip(round((x−min)/step), 0, 65534) − 32767  →  decode x = min + (q+32767)·step.
    Sentinel q = −32768 = NaN. Max-Rundungsfehler ≤ step/2 je Spalte — Roundtrip wird HIER geprüft.
    Kanonische Quelle bleibt Freeze v1.0 (Hinweis in Karte + WP-025 §6a).
  - Ergebnis: 21,6 MB f32/f64 → ~9 MB .gz; Browser-Cache (IndexedDB) macht Wiederbesuche sofort.

Regeln: P-1 (nur lesen aus out/, schreiben nur nach space_static/data/).
Usage: python3 build_space_static.py
"""
from __future__ import annotations

import gzip
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

TOOL_DIR = Path(__file__).resolve().parent
SPACE_DIR = TOOL_DIR / "space_static" / "data"
BUNDLE = TOOL_DIR / "space" / "data"
TFS = ["1h", "4h", "1d"]
NAN_SENTINEL = -32768
N_FEAT = 43


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def quantize(X: np.ndarray) -> tuple[np.ndarray, list[dict]]:
    """Spaltenweise int16-Quantisierung; NaN → Sentinel −32768. Gibt (i16, quant-Meta) zurück."""
    q = np.empty(X.shape, dtype=np.int16)
    meta = []
    for j in range(X.shape[1]):
        col = X[:, j].astype(np.float64)
        finite = col[np.isfinite(col)]
        lo = float(finite.min()) if finite.size else 0.0
        hi = float(finite.max()) if finite.size else 0.0
        if hi <= lo:
            hi = lo + 1e-9
        step = (hi - lo) / 65534.0
        out = np.full(col.shape, NAN_SENTINEL, dtype=np.int64)
        m = np.isfinite(col)
        out[m] = np.rint((col[m] - lo) / step).astype(np.int64) + (-32767)
        out[m] = np.clip(out[m], -32767, 32767)
        q[:, j] = out.astype(np.int16)
        meta.append({"min": lo, "max": hi, "step": step})
    return q, meta


def dequantize_max_error(X: np.ndarray, q: np.ndarray, meta: list[dict]) -> float:
    """Roundtrip-Prüfung: max |X − dequant(q)| über alle finiten Werte."""
    worst = 0.0
    for j in range(X.shape[1]):
        col = X[:, j].astype(np.float64)
        m = np.isfinite(col)
        if not m.any():
            continue
        d = meta[j]
        back = d["min"] + (q[m, j].astype(np.float64) + 32767.0) * d["step"]
        worst = max(worst, float(np.max(np.abs(col[m] - back))))
    return worst


def build_tf(tf: str, ohlc: dict, feats: dict) -> dict:
    times = ohlc[f"{tf}_times"].astype(np.float64)
    ftimes = feats[f"{tf}_times"].astype(np.float64)
    X = feats[f"{tf}_X"].astype(np.float32)
    assert X.shape == (len(ftimes), N_FEAT)

    q, quant_meta = quantize(X)
    err = dequantize_max_error(X, q, quant_meta)
    worst_step = max(d["step"] for d in quant_meta)
    assert err <= worst_step / 2 + 1e-9, f"Roundtrip-Verletzung: {err} > {worst_step/2}"

    blob = bytearray()
    sections: dict[str, dict] = {}

    def add(name: str, arr: np.ndarray, dtype: str, shape: list[int]) -> None:
        b = arr.astype(np.dtype(dtype) if dtype != "i16" else np.int16).tobytes() \
            if dtype != "i16" else arr.tobytes()
        sections[name] = {"off": len(blob), "bytes": len(b), "dtype": dtype, "shape": shape}
        blob.extend(b)

    add("times", times, "f8", [len(times)])
    add("ftimes", ftimes, "f8", [len(ftimes)])
    for k in ("open", "high", "low", "close", "volume"):
        add(k, ohlc[f"{tf}_{k}"].astype(np.float32), "f4", [len(times)])
    add("X", q, "i2", list(q.shape))

    out = SPACE_DIR / f"{tf}.bin.gz"
    with out.open("wb") as fh:
        with gzip.GzipFile(fileobj=fh, mode="wb", compresslevel=9, mtime=0) as gz:
            gz.write(bytes(blob))

    return {
        "file": f"{tf}.bin.gz",
        "bytes_gz": out.stat().st_size,
        "bytes_raw": len(blob),
        "sha256_gz": sha256_file(out),
        "max_quant_error": err,
        "sections": sections,
        "quant": quant_meta,
    }


def main() -> None:
    SPACE_DIR.mkdir(parents=True, exist_ok=True)
    ohlc = np.load(BUNDLE / "btc_ohlc.npz")
    feats = np.load(BUNDLE / "btc_tf_features.npz", allow_pickle=False)
    meta = json.loads((BUNDLE / "meta.json").read_text(encoding="utf-8"))

    manifest = {
        "version": 3,
        "build_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "freeze_sha256": meta["freeze_sha256"],
        "git_commit": meta["git_commit"],
        "source": meta["source"],
        "symbol": meta["symbol"],
        "disclaimer": meta["disclaimer"],
        "note_quant": "Feature-Matrix X je TF int16 quantisiert (Sentinel -32768 = NaN); "
                      "Kanonik = Freeze v1.0 — max. Rundungsfehler je TF im Manifest.",
        "cols": {tf: json.loads(str(feats[f"{tf}_cols"])) for tf in TFS},
        "bundles": {},
    }
    total_gz = 0
    for tf in TFS:
        b = build_tf(tf, ohlc, feats)
        manifest["bundles"][tf] = b
        total_gz += b["bytes_gz"]
        print(f"  {tf}: raw {b['bytes_raw']/1e6:.1f} MB → gz {b['bytes_gz']/1e6:.1f} MB · "
              f"max Quant-Fehler {b['max_quant_error']:.2e}")

    manifest["lesart"] = None
    lesart_path = BUNDLE / "btc_lesart.json"
    if lesart_path.exists():
        les = json.loads(lesart_path.read_text(encoding="utf-8"))
        m = les["meta"]
        raw = json.dumps(les, ensure_ascii=False).encode("utf-8")
        out_l = SPACE_DIR / "lesart.json.gz"
        with out_l.open("wb") as fh:
            with gzip.GzipFile(fileobj=fh, mode="wb", compresslevel=9, mtime=0) as gz:
                gz.write(raw)
        manifest["lesart"] = {
            "file": "lesart.json.gz", "bytes_gz": out_l.stat().st_size,
            "sha256": sha256_file(out_l), "n_hist": m["n_hist"], "n_live": m["n_live"],
            "hist_start_utc": m["hist_start_utc"], "hist_end_utc": m["hist_end_utc"],
            "oos_gap_utc": m["oos_gap_utc"], "live_start_utc": m["live_start_utc"],
            "model": m["model"], "label": m["label"], "note_unclipped": m.get("note_unclipped"),
            "d21_note": m["d21_note"],
        }
        total_gz += out_l.stat().st_size
        print(f"  lesart: {m['n_hist']} hist + {m['n_live']} live Stellen → "
              f"{out_l.stat().st_size/1e3:.0f} KB gz (OOS-Schonfenster unbefragt, D-21)")

    for old in SPACE_DIR.iterdir():
        if old.name not in {f"{tf}.bin.gz" for tf in TFS} | {"manifest.json", "lesart.json.gz"}:
            old.unlink()  # nur selbst generierte V1-Rohdateien entfernen (regenerierbar)
    (SPACE_DIR / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Fertig: {total_gz/1e6:.1f} MB gesamt (gzip) → {SPACE_DIR}")


if __name__ == "__main__":
    main()
