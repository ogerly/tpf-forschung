#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
shadow_predict.py — D-45a Stufe b (TPF-WP-029): tägliches Live-Prediction-Log des
gefrorenen Erstmodells m4-v1.0 auf dem wachsenden Shadow-Bestand.

PRINZIP (keine Formel-Kopien — Import-Reuse, Null-Drift-by-Construction):
  - 387 Basis-Features: pdm.syn_s_total(t1, c1)  = GLEICHER Codepfad wie m2_features.main
  - 3 kausale Kreuzungsalter: pdm.m1_features(rows, t_sel, S, T12, C12)  (PAIRS_12H)
  - 12h-Serie: m2f.resample_completed
  - Richtung (D-53): pdm.zigzag_confirm — Bein = nach zuletzt BESTÄTIGTEM Pivot
  - Modelle: out/m4_model/m4_m1_{amp,dur}_q50.joblib (Freeze v1.0, af72229d…)

Daten: kombinierte 1m-Serie = data/klines/{SYM}_1m_full.npy (D-47) + data/shadow/{SYM}_1m_shadow.npy
(dedup + sort). Kanonische Daten/Out-Dirs werden NIE angetastet (P-1).

Ausgabe: out/shadow_predictions/{SYM}_predictions.jsonl (append-only, atomar, idempotent —
Catch-up: alle 12h-Grid-Punkte seit der letzten Zeile; 2. Lauf = 0 neue Zeilen).

I-7: Forschungsmodell — keine Handelssignale. ETH = Cross-Asset (explorativ; Phase-E-OOS:
amp-Transfer negativ — Erwartung: ETH-Predictions deskriptiv, kein Claim).

Eval-Termine (WP-029 D-3, fixiert vor dem ersten Append): E1 2027-03-31 · E2 2027-06-30 ·
E3 2027-09-30 · E4 2027-12-31 (Jahres-Eval OOS-2027; kein Retraining vor E4).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TPF_ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(TPF_ROOT, "WORKING", "TOOLS"))
sys.path.insert(0, os.path.join(TPF_ROOT, "WORKING", "TOOLS", "phase_d"))

import m2_features as m2f          # noqa: E402
import phase_d_modeling as pdm     # noqa: E402

OUT_DIR = os.path.join(TPF_ROOT, "out", "shadow_predictions")
MODEL_DIR = os.path.join(TPF_ROOT, "out", "m4_model")
FRAC_K3 = 3.0                       # k3 (D-39-Startfamilie, 12h)
SYMBOLS_DEFAULT = ("BTCUSDT", "ETHUSDT")   # XRP: Klines-Backfill nötig (WP-029 D-2)


def iso(ms: int) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ms / 1000))


def sha256_file(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def combined_1m(sym: str) -> tuple[np.ndarray, np.ndarray]:
    """Klines-Vollhistorie (D-47) + Shadow-Tail → sortierte, deduplizierte 1m-Serie."""
    k = np.load(os.path.join(TPF_ROOT, "data", "klines", f"{sym}_1m_full.npy"))
    s = np.load(os.path.join(TPF_ROOT, "data", "shadow", f"{sym}_1m_shadow.npy"))
    ck = 4 if k.shape[1] > 4 else 1     # Klines=OHLCV (Spalte 4 = Close); Shadow=[Zeit, Close]
    cs = 1 if s.shape[1] <= 4 else 4
    t = np.concatenate([k[:, 0].astype(np.int64), s[:, 0].astype(np.int64)])
    c = np.concatenate([k[:, ck].astype(np.float64), s[:, cs].astype(np.float64)])
    del k, s
    order = np.lexsort((t,))          # stabil sortiert nach Zeit
    t, c = t[order], c[order]
    keep = np.ones(len(t), dtype=bool)
    keep[1:] = t[1:] != t[:-1]        # Overlap der Archive → dedup (nimm die erste = klines)
    return t[keep], c[keep]


def predict_symbol(sym: str, ref_dir: str, log: dict) -> None:
    t1, c1 = combined_1m(sym)
    n_merge = len(t1)
    start_bound = int(np.load(os.path.join(ref_dir, "times.npy"))[-1])  # Freeze-Stand der kanonischen Matrix

    # --- t1 PARITY: Rebuild auf Klines-ALONE vs. kanonische Matrix — zeilengleich beim
    #     kanonischen Endzeitstempel (Klines gehen weiter als die M2-Matrix!) ---
    parity_ref = os.path.join(ref_dir, "S_total.npy")
    if parity_ref:
        k = np.load(os.path.join(TPF_ROOT, "data", "klines", f"{sym}_1m_full.npy"))
        t_par, c_par = k[:, 0].astype(np.int64), k[:, 4].astype(np.float64)
        del k
        S_par, idx_par = pdm.syn_s_total(t_par, c_par)
        t_master_par = t_par[idx_par]
        ref_times = np.load(os.path.join(ref_dir, "times.npy")).astype(np.int64)
        t_ref = int(ref_times[-1])
        j_ref = int(np.searchsorted(t_master_par, t_ref))
        assert t_master_par[j_ref] == t_ref, f"t1: kanonischer Endzeitstempel fehlt im Rebuild ({sym})"
        ref_last = np.asarray(np.load(parity_ref, mmap_mode="r")[-1], dtype=np.float32)
        new_last = np.asarray(S_par[j_ref], dtype=np.float32)
        d = np.abs(new_last - ref_last)
        rel = float(np.nanmax(d / np.maximum(np.abs(ref_last), 1e-9)))
        exact = bool(np.array_equal(new_last, ref_last, equal_nan=True))
        assert np.allclose(new_last, ref_last, rtol=1e-5, atol=1e-7, equal_nan=True), \
            f"t1 PARITY FAIL ({sym}): max rel {rel:.2e}"
        log["checks"][f"t1_parity_{sym}"] = {"bit_exakt": exact, "max_rel": rel,
                                             "ref_last_t": iso(t_ref),
                                             "rebuild_rows": int(idx_par.size),
                                             "ref_rows": int(len(ref_times))}
        del S_par
        print(f"  [t1] PARITY {sym} @ {iso(t_ref)}: {'BIT-EXAKT' if exact else f'rel {rel:.2e}'} OK",
              flush=True)

    # --- Features auf kombinierter Serie (gleicher Codepfad) ---
    S, idx = pdm.syn_s_total(t1, c1)
    t_rows = t1[idx]
    T12c, C12c = m2f.resample_completed(t1, c1, pdm.DT_MS["12h"])

    # --- kausales Bein (D-53) über die volle 12h-Historie ---
    frac = FRAC_K3 * float(pdm.sigma_sel_of("12h"))
    tp_i, tp_d, tp_c = pdm.zigzag_confirm(C12c, frac)
    confirm_close_t = T12c[tp_c].astype(np.int64) + pdm.DT_MS["12h"]

    # --- Catch-up: alle 12h-Grid-Punkte seit letzter Prediction ---
    pred_path = os.path.join(OUT_DIR, f"{sym}_predictions.jsonl")
    last_t = -1
    if os.path.exists(pred_path):
        with open(pred_path, "rb") as f:
            for line in f:
                if line.strip():
                    last_t = json.loads(line)["t_dec"]
    tt_all = (T12c + pdm.DT_MS["12h"]).astype(np.int64)
    lo = max(last_t, start_bound)     # Catch-up erst ab Matrix-Freeze-Stand (Live-Journal, WP-029 §5.1)
    todo = tt_all[(tt_all > lo) & (tt_all <= t1[-1])]

    amp_model = _load_model("amp")
    dur_model = _load_model("dur")
    rows_out = 0
    for tt in todo:
        j = int(np.searchsorted(t_rows, tt, side="left"))
        if j >= len(t_rows) or t_rows[j] != tt:
            log["checks"].setdefault("skipped_grid", []).append(iso(int(tt)))  # Lücken-Gridpunkt
            continue
        kb = int(np.searchsorted(confirm_close_t, tt, side="right")) - 1
        bein = None if kb < 0 else ("aufwärts" if tp_d[kb] == -1 else "abwärts")
        X = pdm.m1_features(np.array([j]), np.array([t_rows[j]]), S, T12c, C12c)
        if not np.isfinite(X).all():
            continue
        amp = float(amp_model.predict(X)[0])
        dur = float(dur_model.predict(X)[0])
        rec = {"t_dec": int(tt), "t_dec_utc": iso(int(tt)),
               "last_candle_utc": iso(int(t1[-1])), "bein": bein,
               "amp_pred_pct": round(amp * 100, 4), "dur_pred_min": round(dur, 1),
               "model": "m4-v1.0 (Freeze v1.0, af72229d…)", "symbol": sym,
               "cross_asset": sym != "BTCUSDT"}
        _append_atomic(pred_path, rec)
        rows_out += 1
    log["symbols"][sym] = {"merged_rows": n_merge, "master_rows": int(idx.size),
                           "last_candle": iso(int(t1[-1])), "new_predictions": rows_out,
                           "total_predictions": _count(pred_path)}
    del S
    print(f"  [{sym}] +{rows_out} Predictions (Bestand {_count(pred_path)}) "
          f"· letzte Kerze {iso(int(t1[-1]))}", flush=True)


def _load_model(kind: str):
    import joblib
    return joblib.load(os.path.join(MODEL_DIR, f"m4_m1_{kind}_q50.joblib"))


def _append_atomic(path: str, rec: dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path) if not os.path.exists(path) else _append_line(path, tmp)


def _append_line(path: str, tmp: str) -> None:
    with open(tmp, "r", encoding="utf-8") as f:
        line = f.read()
    with open(path, "a", encoding="utf-8") as f:
        f.write(line)
    os.remove(tmp)


def _count(path: str) -> int:
    if not os.path.exists(path):
        return 0
    with open(path, "rb") as f:
        return sum(1 for l in f if l.strip())


def main() -> int:
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    log = {"generated_utc": iso(int(time.time() * 1000)), "checks": {}, "symbols": {},
           "model_shas": {f: sha256_file(os.path.join(MODEL_DIR, f))
                          for f in ("m4_m1_amp_q50.joblib", "m4_m1_dur_q50.joblib", "m4_features.json")},
           "eval_termine": ["2027-03-31", "2027-06-30", "2027-09-30", "2027-12-31"]}
    print("== shadow_predict (D-45a Stufe b, WP-029) ==", flush=True)
    for sym in SYMBOLS_DEFAULT:
        ref_dir = (os.path.join(TPF_ROOT, "out", "m2") if sym == "BTCUSDT"
                   else os.path.join(TPF_ROOT, "out", "eth_m2"))
        predict_symbol(sym, ref_dir, log)
    log["elapsed_s"] = round(time.time() - t0, 1)
    with open(os.path.join(OUT_DIR, "last_run.json"), "w", encoding="utf-8") as f:
        json.dump(log, f, indent=1, ensure_ascii=False)
    print(f"== fertig in {log['elapsed_s']}s → {OUT_DIR} ==", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
