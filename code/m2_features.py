#!/usr/bin/env python3
"""M2 — Feature-Engine (TPF/WH-001 §3/§5; Entscheidungen D-7, D-8, D-10).

Baut die **sauberen Trainingsdaten**: für jeden Master-Zeitstempel $t$ (1m-Takt, D-10)
den vollständigen Multi-Intervall-Zustandsvektor $\vec{S}_{total}(t)$ über alle 9 TFs
(387 Features + Preis) — „ein Raum über alle Intervalle" (Nutzer, D-10).

Regeln (WH-001):
- MA-Satz {2,5,9,20,50,100,200}, **SMA** (Arbeitsannahme F-5), **MA200 = Referenzachse** (I-5)
- Features je TF: d_k (7), C (1), v_k (7, in %/Stunde), a_k (7, Lag n=3 Kerzen), Δ_j,k (21) = **43**
- **No-Look-Ahead (I-1):** Zeile $t$ nutzt NUR Kerzen, die um Zeit $t$ abgeschlossen sind
  (TF-Kerze mit Open $T$ gilt ab $T + dt_{TF}$); Preis($t$) = Close der um $t$ abgeschlossenen 1m-Kerze
- Lücken (echte Binance-Halts, M1): letzte vorhandene Kerze ≤ $T^*$ wird genutzt (natürliches Überbrücken)

Ausgaben:
- out/m2/S_total.npy         (M, 388) float32 — kanonische Trainingsmatrix
- out/m2/times.npy           (M,) int64 ms — Zeitstempel der Zeilen
- out/m2/column_names.json   (388 Namen)
- out/m2/tf_features/<tf>.npy (N_TF, 43) + <tf>_times.npy — je TF, gültige Zeilen (für M3-Exploration)
- out/m2/m2_report.json      (Parameter, Prüfsteine, Distribution, SHA-256)

Prüfsteine (automatisch, Exit-Code 1 bei Fehlschlag):
- **Flat-Test:** konstanter Close → alle Features = 0 (Pipeline-Wiring)
- **No-Look-Ahead-Spot-Check:** 50 Zufallszeilen, 1m- und 5m-Block per unabhängigem naiven Re-Compute
- NaN-/Shape-Check, Determinismus (SHA-256 der Matrix)

Nur numpy + Standardbibliothek. Lokal, kein Cloud (I-2).
Pfad-Hinweis (AGENTS.md): Skript in WORKING/TOOLS/ → Root = parents[2] = TPF-Ordner.

Asset-Parameterisierung (WP-015 §4.3, Default = BTC → Verhalten unverändert):
  TPF_SYMBOL   Daten-Symbol (Default BTCUSDT → data/BTCUSDT_1m.npy)
  TPF_M2_OUT   Ausgabe-Dir (Default out/m2; ETH: out/eth_m2)
Beispiel ETH: TPF_SYMBOL=ETHUSDT TPF_M2_OUT=$PWD/out/eth_m2 python3 m2_features.py
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
# Asset-Parameterisierung (WP-015 §4.3): Env-Overrides, Default = BTC → Verhalten unverändert.
#   TPF_SYMBOL      Symbol-Prefix der Daten (Default BTCUSDT)
#   TPF_M2_OUT      M2-Ausgabe-Dir (Default out/m2; ETH: out/eth_m2)
SYMBOL = os.environ.get("TPF_SYMBOL", "BTCUSDT")
OUT_DIR = Path(os.environ.get("TPF_M2_OUT", str(ROOT / "out" / "m2")))

ORDER = ["1m", "5m", "15m", "30m", "1h", "4h", "6h", "12h", "1d"]
DT_MS = {
    "1m": 60_000, "5m": 300_000, "15m": 900_000, "30m": 1_800_000,
    "1h": 3_600_000, "4h": 14_400_000, "6h": 21_600_000,
    "12h": 43_200_000, "1d": 86_400_000,
}
PERIODS = [2, 5, 9, 20, 50, 100, 200]
N_LAG = 3                       # Kerzen-Lag für v_k / a_k (WH-001 §3.3)
WARMUP = 200 - 1 + 2 * N_LAG    # 205: erste gültige Kerze (MA200 + 2 Lags), 0-basiert
PAIRS = [(j, k) for j in PERIODS for k in PERIODS if j < k]   # 21 Paare
N_FEAT_TF = 43                  # 7 d + 1 C + 7 v + 7 a + 21 Δ
ONE_M = 60_000


def iso(ms: int) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ms / 1000))


def load_1m() -> tuple[np.ndarray, np.ndarray]:
    a = np.load(DATA_DIR / f"{SYMBOL}_1m.npy")
    return a[:, 0].astype(np.int64), a[:, 1].astype(np.float64)


def resample_completed(t1: np.ndarray, c1: np.ndarray, dt: int) -> tuple[np.ndarray, np.ndarray]:
    """Abgeschlossene TF-Kerzen aus 1m (WH-001 D-8; identisch zur M1-Synthese)."""
    last_completed_1m = int(t1[-1]) + ONE_M
    bucket_starts = (t1 // dt) * dt
    uniq = np.unique(bucket_starts)
    idx_last = np.searchsorted(t1, uniq + dt, side="left") - 1
    valid = (uniq + dt) <= last_completed_1m
    return uniq[valid].astype(np.int64), c1[idx_last[valid]].astype(np.float64)


def sma(closes: np.ndarray, k: int) -> np.ndarray:
    """SMA via kumulierter Summe (O(n)); NaN vor Warmup (Index < k-1)."""
    cs = np.empty(len(closes) + 1, dtype=np.float64)
    cs[0] = 0.0
    np.cumsum(closes, out=cs[1:])
    out = np.full(len(closes), np.nan)
    out[k - 1:] = (cs[k:] - cs[:-k]) / k
    return out


def tf_feature_block(closes: np.ndarray, dt_hours: float) -> np.ndarray:
    """(n, 43) Feature-Block für eine TF; NaN vor Index WARMUP.

    Spaltenreihenfolge: d2..d200, C, v2..v200, a2..a200, dann 21 Δ-Paare (j,k), j<k.
    - d_k    = (MA_k − MA200)/MA200 × 100                       [%]
    - C      = mean_k |MA_k − mean(MA)| / MA200 × 100           [%]
    - v_k    = (MA_k[i] − MA_k[i−n])/MA_k[i−n] × 100 / (n·dt_h) [%/Stunde]
    - a_k    = v_k[i] − v_k[i−n]                                 [%/Stunde pro Lag]
    - Δ_j,k  = (MA_j − MA_k)/MA200 × 100                         [%]
    """
    n = len(closes)
    mas = {k: sma(closes, k) for k in PERIODS}
    ma200 = mas[200]
    mean_ma = np.mean([mas[k] for k in PERIODS], axis=0)

    d = {k: (mas[k] - ma200) / ma200 * 100.0 for k in PERIODS}
    C = np.mean([np.abs(mas[k] - mean_ma) for k in PERIODS], axis=0) / ma200 * 100.0

    scale = N_LAG * dt_hours
    v = {}
    for k in PERIODS:
        arr = np.full(n, np.nan)
        lo = mas[k][199:n - N_LAG]
        hi = mas[k][199 + N_LAG:]
        arr[199 + N_LAG:] = (hi - lo) / lo * 100.0 / scale
        v[k] = arr
    a = {}
    for k in PERIODS:
        arr = np.full(n, np.nan)
        arr[199 + 2 * N_LAG:] = v[k][199 + 2 * N_LAG:] - v[k][199 + N_LAG:n - N_LAG]
        a[k] = arr

    delta = {(j, kk): (mas[j] - mas[kk]) / ma200 * 100.0 for (j, kk) in PAIRS}

    cols = [d[k] for k in PERIODS] + [C] + [v[k] for k in PERIODS] + [a[k] for k in PERIODS] + [delta[p] for p in PAIRS]
    block = np.column_stack(cols).astype(np.float32)
    block[:WARMUP, :] = np.nan
    return block


def column_names() -> list[str]:
    names = ["price"]
    base = ["d%d" % k for k in PERIODS] + ["C"] + ["v%d" % k for k in PERIODS] + ["a%d" % k for k in PERIODS] + ["D%d_%d" % p for p in PAIRS]
    for tf in ORDER:
        names += [f"{tf}.{b}" for b in base]
    assert len(names) == 1 + 9 * N_FEAT_TF
    return names


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def flat_test() -> str:
    """Prüfstein: konstanter Close → alle Features exakt 0."""
    c = np.full(1000, 100.0)
    block = tf_feature_block(c, 1.0 / 60)
    valid = block[WARMUP:]
    err = float(np.max(np.abs(valid)))
    if not np.all(np.isfinite(valid)) or err > 1e-6:
        raise AssertionError(f"Flat-Test fehlgeschlagen (max|val|={err})")
    return f"OK — max|Feature| = {err:.2e}"


def lookahead_spot_check(t1, c1, T5, C5, M, t_rows, mat, seed=42) -> dict:
    """Prüfstein: 50 Zufallszeilen, 1m- & 5m-Block per unabhängigem naiven Re-Compute."""
    rng = np.random.default_rng(seed)
    rows = rng.choice(M, size=50, replace=False)
    base = ["d%d" % k for k in PERIODS] + ["C"] + ["v%d" % k for k in PERIODS] + ["a%d" % k for k in PERIODS] + ["D%d_%d" % p for p in PAIRS]
    assert len(base) == N_FEAT_TF
    block_start = {"1m": 1, "5m": 1 + N_FEAT_TF}   # 0-basierte Startspalte je TF-Block

    def naive(closes: np.ndarray, pos: int, dt_hours: float) -> dict:
        def ma_at(i: int, k: int) -> float:
            return float(np.mean(closes[i - k + 1:i + 1]))
        ma = {k: ma_at(pos, k) for k in PERIODS}
        ma200 = ma[200]
        scale = N_LAG * dt_hours
        def v_at(i: int, k: int) -> float:
            return (ma_at(i, k) - ma_at(i - N_LAG, k)) / ma_at(i - N_LAG, k) * 100.0 / scale
        out = {"C": float(np.mean([abs(ma[k] - np.mean(list(ma.values()))) for k in PERIODS]) / ma200 * 100.0)}
        for k in PERIODS:
            out[f"d{k}"] = (ma[k] - ma200) / ma200 * 100.0
            out[f"v{k}"] = v_at(pos, k)
            out[f"a{k}"] = out[f"v{k}"] - v_at(pos - N_LAG, k)
        for (j, kk) in PAIRS:
            out[f"D{j}_{kk}"] = (ma[j] - ma[kk]) / ma200 * 100.0
        return out

    max_diff = 0.0
    worst = None
    for r in rows:
        t = int(t_rows[r])
        # --- 1m-Block ---
        pos1 = int(np.searchsorted(t1, t - ONE_M, side="right")) - 1
        ref1 = naive(c1, pos1, ONE_M / 3_600_000)
        for i, b in enumerate(base):
            got = float(mat[r, block_start["1m"] + i])
            want = ref1[b]
            d = abs(got - want) / max(1.0, abs(want))
            if d > max_diff:
                max_diff, worst = d, f"1m.{b} @ {iso(t)}"
        # --- 5m-Block ---
        pos5 = int(np.searchsorted(T5, t - DT_MS["5m"], side="right")) - 1
        ref5 = naive(C5, pos5, DT_MS["5m"] / 3_600_000)
        for i, b in enumerate(base):
            got = float(mat[r, block_start["5m"] + i])
            want = ref5[b]
            d = abs(got - want) / max(1.0, abs(want))
            if d > max_diff:
                max_diff, worst = d, f"5m.{b} @ {iso(t)}"
    ok = max_diff < 1e-3
    return {"ok": ok, "rows": len(rows), "max_rel_diff": max_diff, "worst": worst}


def main() -> int:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "tf_features").mkdir(exist_ok=True)

    t1, c1 = load_1m()
    N = int(t1.size)
    report: dict = {
        "milestone": "M2",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "spec": "WH-001 v1.2 (§3 Math-Modell, §5 M2, D-7/D-8/D-10)",
        "params": {
            "tf_order": ORDER,
            "dt_ms": DT_MS,
            "periods": PERIODS,
            "ma_type": "SMA (Arbeitsannahme F-5)",
            "n_lag": N_LAG,
            "warmup_index": WARMUP,
            "features_per_tf": N_FEAT_TF,
            "master_clock": "1m (D-10)",
            "alignment": "Zeile t nutzt nur Kerzen, die um t abgeschlossen sind (No-Look-Ahead I-1)",
            "v_unit": "%/Stunde",
        },
        "input": {"symbol": SYMBOL, "file": f"data/{SYMBOL}_1m.npy", "rows": N, "first": iso(int(t1[0])), "last_open": iso(int(t1[-1]))},
        "checks": {},
    }

    # Prüfstein 1: Flat-Test
    report["checks"]["flat_test"] = flat_test()
    print("Flat-Test:", report["checks"]["flat_test"])

    # Master-Zeilen: erste, bei denen alle 9 TFs gültig sind
    pos_all = {}
    for tf in ORDER:
        T, C = resample_completed(t1, c1, DT_MS[tf])
        pos = np.searchsorted(T, t1 - DT_MS[tf], side="right") - 1
        pos_all[tf] = (T, C, pos)
    valid_row = np.all([pos >= WARMUP for (_, _, pos) in pos_all.values()], axis=0)
    idx = np.where(valid_row)[0]
    M = int(idx.size)
    t_rows = t1[idx]
    print(f"Master-Zeilen: {M:,} (von {N:,}; Warmup-Cut: {iso(int(t_rows[0]))} → {iso(int(t_rows[-1]))} UTC)")

    # Preis(t) = Close der um t abgeschlossenen 1m-Kerze
    pos_price = np.searchsorted(t1, t_rows - ONE_M, side="right") - 1
    price = c1[pos_price].astype(np.float32)

    # Ausgabe-Matrix (memmap — kein RAM-Peak über ~7 GB)
    mat_path = OUT_DIR / "S_total.npy"
    mat = np.lib.format.open_memmap(mat_path, mode="w+", dtype=np.float32, shape=(M, 1 + 9 * N_FEAT_TF))
    mat[:, 0] = price
    np.save(OUT_DIR / "times.npy", t_rows)

    names = column_names()
    off = 1
    for tf in ORDER:
        T, C, pos = pos_all[tf]
        dt_hours = DT_MS[tf] / 3_600_000
        block = tf_feature_block(C, dt_hours)
        # je-TF-Dateien (nur gültige Zeilen = ab TF-Warmup, NaN-frei)
        np.save(OUT_DIR / "tf_features" / f"{tf}.npy", block[WARMUP:].astype(np.float32, copy=False))
        np.save(OUT_DIR / "tf_features" / f"{tf}_times.npy", T[WARMUP:])
        # in die Master-Matrix (nur die gültigen Master-Zeilen)
        mat[:, off:off + N_FEAT_TF] = block[pos[idx]]
        off += N_FEAT_TF
        print(f"  {tf:<4} {T.size:>10,} Kerzen  Block OK → Spalten {off - N_FEAT_TF}..{off - 1}")
    mat.flush()

    # Prüfstein 2: No-Look-Ahead-Spot-Check (1m + 5m)
    T5, C5, _ = pos_all["5m"]
    report["checks"]["no_lookahead_spot"] = lookahead_spot_check(t1, c1, T5, C5, M, t_rows, mat)
    print("No-Look-Ahead-Spot-Check:", report["checks"]["no_lookahead_spot"])

    # Prüfstein 3: NaN/Shape
    sample = np.load(mat_path, mmap_mode="r")
    n_nan = int(np.isnan(sample).sum())
    report["checks"]["nan_check"] = {"ok": n_nan == 0, "nan_count": n_nan}
    report["checks"]["shape"] = {"ok": sample.shape == (M, 388), "shape": list(sample.shape)}

    # Distribution (Orientierung für M3): Verdichtung C je TF
    dist = {}
    for tf in ["1m", "1h", "1d"]:
        T, C, pos = pos_all[tf]
        block = tf_feature_block(C, DT_MS[tf] / 3_600_000)
        cv = block[WARMUP:, 7]   # C-Spalte (Index 7 = nach den 7 d-Spalten)
        tv = T[WARMUP:]
        order_asc = np.argsort(cv)[:3]
        order_desc = np.argsort(cv)[-3:]
        dist[tf] = {
            "min": float(cv.min()), "median": float(np.median(cv)), "max": float(cv.max()),
            "most_compressed": [(iso(int(tv[i])), round(float(cv[i]), 3)) for i in order_asc],
            "most_fanned": [(iso(int(tv[i])), round(float(cv[i]), 3)) for i in order_desc],
        }
    report["distribution_C"] = dist

    # Determinismus / Integrität
    report["output"] = {
        "matrix": str(mat_path), "bytes": mat_path.stat().st_size,
        "sha256": sha256(mat_path),
        "rows": M, "cols": 388,
        "first": iso(int(t_rows[0])), "last": iso(int(t_rows[-1])),
    }
    (OUT_DIR / "column_names.json").write_text(json.dumps(names, indent=2))
    report["elapsed_s"] = round(time.time() - t0, 1)
    (OUT_DIR / "m2_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))

    print()
    print(f"Matrix: {mat_path}  ({M:,} Zeilen × 388 Spalten, {mat_path.stat().st_size / 1e9:.2f} GB, {report['output']['sha256'][:16]}…)")
    # Flat-Test wirft bei Fehlschlag (AssertionError) — Rückkehr hier = bestanden
    all_ok = (report["checks"]["no_lookahead_spot"]["ok"]
              and report["checks"]["nan_check"]["ok"]
              and report["checks"]["shape"]["ok"])
    print(f"Prüfsteine: {'ALLE OK' if all_ok else 'FEHLGESCHLAGEN — s. m2_report.json'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
