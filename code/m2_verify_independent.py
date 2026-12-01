#!/usr/bin/env python3
"""M2 — UNABHÄNGIGE Verifikation der Trainingsmatrix (TPF/WH-001 §3.3, I-1).

Bewusst SEPARATES Skript zu WORKING/TOOLS/m2_features.py (kein gemeinsamer Code):
- Resampling 1m→TF und SMA werden hier eigenständig neu implementiert (naive Fenster-Mittel).
- Zeilen/TFs: 15m, 1h, 1d (die eingebauten Checks der Engine decken nur 1m+5m) + Sonderzeilen.
- Formeln kommen aus WH-001 §3.3 + Alignment-Regel (Zeile t nutzt nur Kerzen, die um t
  abgeschlossen sind; TF-Kerze mit Open T gilt ab T+dt).
- Spalten-Layout wird aus out/m2/column_names.json gelesen (keine eigene Offset-Rechnerei).

Exit 0 = alle verglichenen Zellen innerhalb der Toleranz (float32-Niveau), sonst 1.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
# Asset-Parameterisierung (WP-016 §1b-Muster; Default = BTC → Verhalten unverändert)
SYMBOL = os.environ.get("TPF_SYMBOL", "BTCUSDT")
M2_OUT = Path(os.environ.get("TPF_M2_OUT", str(ROOT / "out" / "m2")))
DT_MS = {
    "15m": 900_000, "1h": 3_600_000, "1d": 86_400_000,
}
PERIODS = [2, 5, 9, 20, 50, 100, 200]
N_LAG = 3
TOL = 1e-5  # relative; float32-Noise ≈ 1e-7, ein Off-by-one Kerze wäre ≥ 1e-2


def iso(ms: int) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ms / 1000))


def build_tf(t1: np.ndarray, c1: np.ndarray, dt: int) -> tuple[np.ndarray, np.ndarray]:
    """Abgeschlossene TF-Kerzen (Open, Close) — eigenständige Implementierung.

    Kerze mit Open T (dt-Bucket) gilt, wenn T+dt ≤ letzter 1m-Open + 1m (abgeschlossen);
    Close = Close der letzten 1m-Kerze im Bucket (Open < T+dt).
    """
    b = (t1 // dt) * dt
    order = np.argsort(b, kind="stable")
    bs, cs = b[order], c1[order]
    ub = np.unique(bs)
    last_idx = np.searchsorted(bs, ub, side="right") - 1   # letzter Eintrag je Bucket (stable Sort)
    T, C = ub, cs[last_idx]
    keep = (T + dt) <= (int(t1[-1]) + 60_000)
    return T[keep].astype(np.int64), C[keep].astype(np.float64)


def naive_row(T: np.ndarray, C: np.ndarray, t: int, dt: int) -> dict:
    """WH-001 §3.3 für Zeile t: letzte TF-Kerze mit T+dt ≤ t; SMA = Fenster-Mittel."""
    i = int(np.searchsorted(T, t - dt, side="right")) - 1
    assert T[i] + dt <= t, "Alignment verletzt (Look-Ahead!)"
    assert i >= 205, "Warmup verletzt"

    def ma(k: int, back: int = 0) -> float:
        return float(np.mean(C[i - back - k + 1: i - back + 1]))

    m = {k: ma(k) for k in PERIODS}
    m200 = m[200]
    scale = N_LAG * (dt / 3_600_000)

    def v(k: int, back: int = 0) -> float:
        m0, m1 = ma(k, back), ma(k, back + N_LAG)
        return (m0 - m1) / m1 * 100.0 / scale

    out: dict = {}
    for k in PERIODS:
        out[f"d{k}"] = (m[k] - m200) / m200 * 100.0
    mean_ma = float(np.mean(list(m.values())))
    out["C"] = float(np.mean([abs(m[k] - mean_ma) for k in PERIODS])) / m200 * 100.0
    for k in PERIODS:
        out[f"v{k}"] = v(k)
        out[f"a{k}"] = v(k) - v(k, N_LAG)
    for j in PERIODS:
        for kk in PERIODS:
            if j < kk:
                out[f"D{j}_{kk}"] = (m[j] - m[kk]) / m200 * 100.0
    return out


def main() -> int:
    a = np.load(ROOT / "data" / f"{SYMBOL}_1m.npy")
    t1, c1 = a[:, 0].astype(np.int64), a[:, 1].astype(np.float64)
    times = np.load(M2_OUT / "times.npy").astype(np.int64)
    mat = np.lib.format.open_memmap(M2_OUT / "S_total.npy", mode="r")
    names = json.loads((M2_OUT / "column_names.json").read_text())
    M = int(times.size)
    assert mat.shape == (M, 388), f"Shape {mat.shape}"

    rows: list[int] = [0, 2_030_077, M - 1]                       # erste, alte Worst-Row, letzte
    rows += [int(r) for r in np.random.default_rng(7).choice(M, size=17, replace=False)]
    rows = sorted(set(rows))

    results = {}
    overall_max = 0.0
    worst = None
    for tf, dt in DT_MS.items():
        T, C = build_tf(t1, c1, dt)
        # Spalten aus column_names.json (keine Offset-Mathematik hier)
        first = names.index(f"{tf}.d2")
        last = names.index(f"{tf}.D100_200")
        assert len(names[first:last + 1]) == 43, f"{tf}-Block ≠ 43 Spalten"
        max_diff, worst_tf = 0.0, None
        for r in rows:
            t = int(times[r])
            ref = naive_row(T, C, t, dt)
            for i, nm in enumerate(names[first:last + 1]):
                got = float(mat[r, first + i])
                want = float(ref[nm.split(".", 1)[1]])
                d = abs(got - want) / max(1.0, abs(want))
                if d > max_diff:
                    max_diff, worst_tf = d, f"{nm} @ {iso(t)}"
        ok = max_diff < TOL
        results[tf] = {"ok": ok, "max_rel_diff": max_diff, "worst": worst_tf, "rows": len(rows)}
        if max_diff > overall_max:
            overall_max, worst = max_diff, tf
        print(f"  {tf:<4} {len(rows)} Zeilen × 43 Features  max_rel_diff = {max_diff:.3e}  "
              f"{'OK' if ok else 'FEHLER: ' + str(worst_tf)}")

    all_ok = all(r["ok"] for r in results.values())
    print(f"\nUnabhängige Verifikation: {'ALLE OK' if all_ok else 'FEHLGESCHLAGEN'} "
          f"(worst: {worst}, max {overall_max:.3e}, Toleranz {TOL:.0e})")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
