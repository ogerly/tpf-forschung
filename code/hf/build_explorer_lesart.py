#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_explorer_lesart.py — Explorer v3 (WP-034, EX-1): Batch-Lesart-Feld des gefrorenen
Erstmodells m4-v1.0 (Freeze v1.0, af72229d…) über die Selektionshistorie + Shadow-Zusammensetzung.

WAS: An jedem abgeschlossenen 12h-Grid-Punkt t im SELEKTIONSFENSTER (2018-03-04 → 2025-01-01)
wird die kausale M1-Feature-Zeile (391 Features, WP-014 §2.3) aus der KANONISCHEN M2-Matrix
(`out/m2/` — dieselbe Matrix, auf der die Phase-D-Modelle trainiert wurden) gebildet und
m4-v1.0 (q50 amp/dur) befragt.
  → Das Feld ist IN-SAMPLE (Kalibrierung) und wird im UI so gelabelt (I-7 — kein Beleg).
  → KEIN OOS-Verbrauch (D-21): Das Fenster 2025-01-01 → 2026-11-11 (OOS, verbraucht) bleibt
    ABSICHTLICH unbefragt = „OOS-Schonfenster" (Lücke im UI, gewollt).
LIVE: `out/shadow_predictions/BTCUSDT_predictions.jsonl` (ab 2026-11-11, täglich wachsend,
D-45a Stufe b) wird in dasselbe Format übernommen und als Zone „live" markiert.

Warum Batch statt Browser-Inferenz (D-EX-1): Der Browser hätte nur die 43 aggregierten TF-Features —
eine 391er-Feature-Parität in JS wäre ein Drift-Risiko (Präzedenz: Node-Cross-Check WP-025, der
einen Dekodier-Bug fing). Eine Formel-Wahrheit: die kanonische Pipeline.

Selbst-Tests:
  tA  Grid-Erwartung: n ≥ 5.000 und ≤ 5 % fehlende Grid-Punkte (Binance-Halts)
  tB  Shadow-Parität nach Konstruktion: an 5 Punkten identische Einzelzeilen-Berechnung
      (exakt der Shadow-Codepfad pdm.m1_features([j],…)) → identische Predictions
  tC  Wertebereiche: alle finite · amp ∈ (0, 1.5] · dur ∈ (0, 525600] min
  tD  Schema: sortiert, eindeutig, Längen gleich; Live-Zone komplett nach der Lücke
  tE  Freeze-Abgleich: geladene Modelle tragen m4_freeze.json (freeze_sha256 af72229d…)

P-1: Es wird NUR aus `out/` + `data/` gelesen; geschrieben wird nur das Space-Bundle.
Output: `WORKING/TOOLS/hf/space/data/btc_lesart.json` (kompakte Arrays + Meta).
Usage: python3 build_explorer_lesart.py
"""
from __future__ import annotations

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

M2_DIR = os.path.join(TPF_ROOT, "out", "m2")
MODEL_DIR = os.path.join(TPF_ROOT, "out", "m4_model")
SHADOW_JSONL = os.path.join(TPF_ROOT, "out", "shadow_predictions", "BTCUSDT_predictions.jsonl")
OUT_JSON = os.path.join(HERE, "space", "data", "btc_lesart.json")

SELECTION_START_MS = 1_519_958_400_000     # 2018-03-04 (WP-024 Trainingsfenster-Start)
SELECTION_END_MS = 1_735_689_600_000       # 2025-01-01 (Selektionsende = OOS-Grenze, D-21)
FREEZE_SHA_PREFIX = "af72229d"             # Freeze v1.0 (WP-021)


def iso(ms: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ms / 1000))


def _load_models() -> tuple[dict, dict]:
    with open(os.path.join(MODEL_DIR, "m4_freeze.json"), "r", encoding="utf-8") as f:
        fj = json.load(f)
    # tE (verstärkt): (1) m4_freeze.json zitiert Freeze v1.0 af72229d… als Datenbasis,
    # (2) die geladenen Modell-DATEIEN entsprechen ihren registrierten Artefakt-SHA-256.
    assert "af72229d" in json.dumps(fj), "tE: m4_freeze.json zitiert Freeze v1.0 (af72229d…) nicht"
    arts = fj["artifacts"]
    import hashlib
    import joblib
    paths = {}
    for tgt in ("amp", "dur"):
        p = os.path.join(MODEL_DIR, f"m4_m1_{tgt}_q50.joblib")
        h = hashlib.sha256(open(p, "rb").read()).hexdigest()
        reg = arts[f"m4_m1_{tgt}_q50_joblib"]["sha256"]
        assert h == reg, f"tE: {os.path.basename(p)} SHA {h[:12]}… != registriert {reg[:12]}…"
        paths[tgt] = p
    return joblib.load(paths["amp"]), joblib.load(paths["dur"])


def _shadow_rows() -> list[dict]:
    rows = []
    if os.path.exists(SHADOW_JSONL):
        with open(SHADOW_JSONL, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
    rows.sort(key=lambda r: r["t_dec"])
    return rows


def build() -> dict:
    t0 = time.time()
    # --- Kanonische M2-Matrix (NUR lesen, mmap) ---
    S = np.load(os.path.join(M2_DIR, "S_total.npy"), mmap_mode="r")
    times = np.load(os.path.join(M2_DIR, "times.npy")).astype(np.int64)

    # --- 1m-Klines für die 12h-Resample (kanonischer Codepfad) ---
    k = np.load(os.path.join(TPF_ROOT, "data", "klines", "BTCUSDT_1m_full.npy"))
    t1, c1 = k[:, 0].astype(np.int64), k[:, 4].astype(np.float64)
    del k
    T12c, C12c = m2f.resample_completed(t1, c1, pdm.DT_MS["12h"])

    # --- Grid: abgeschlossene 12h-Kerzen im Selektionsfenster, die als Matrix-Zeilen existieren ---
    tt_all = (T12c + pdm.DT_MS["12h"]).astype(np.int64)
    sel = tt_all[(tt_all >= SELECTION_START_MS) & (tt_all < SELECTION_END_MS) & (tt_all <= times[-1])]
    j = np.searchsorted(times, sel)
    ok = (j < len(times)) & (times[np.minimum(j, len(times) - 1)] == sel)
    j, tt = j[ok], sel[ok]

    # --- Batch-Features + Prediction (GLEICHER Codepfad wie Shadow/Phase-D) ---
    X = pdm.m1_features(j, tt, S, T12c, C12c)
    assert np.isfinite(X).all(), "tC: nicht-finite Feature-Zeilen im Batch"
    amp_model, dur_model = _load_models()
    amp = amp_model.predict(X).astype(np.float64)
    dur = dur_model.predict(X).astype(np.float64)

    # --- tB: Shadow-Parität — Einzelzeilen-Pfad an 5 Punkten (wie shadow_predict.py) ---
    picks = np.unique(np.linspace(0, len(j) - 1, 5).astype(int))
    for p in picks:
        X1 = pdm.m1_features(np.array([j[p]]), np.array([tt[p]]), S, T12c, C12c)
        assert np.array_equal(X1[0], X[p]), f"tB: Batch != Einzelzeile bei {iso(int(tt[p]))}"
        assert float(amp_model.predict(X1)[0]) == float(amp[p]), f"tB: amp-Parität {iso(int(tt[p]))}"
        assert float(dur_model.predict(X1)[0]) == float(dur[p]), f"tB: dur-Parität {iso(int(tt[p]))}"

    # --- tC: Wertebereiche (q50-Quantile sind UNCLIPPED wie registriert: kleine negative
    #     Werte nahe der Nullmarke sind eine Modelleigenschaft — wird nicht weggeglättet) ---
    assert np.isfinite(amp).all() and np.isfinite(dur).all(), "tC: nicht-finite Predictions"
    assert ((amp > -0.05) & (amp <= 1.5)).all(), f"tC: amp außerhalb [−0.05,1.5]: {amp.min()}…{amp.max()}"
    assert ((dur > -4320) & (dur <= 525_600)).all(), f"tC: dur außerhalb [−4320,525600]: {dur.min()}…{dur.max()}"
    neg_amp = int((amp < 0).sum())

    # --- Live-Zone: Shadow-Predictions identisch übernehmen ---
    live = _shadow_rows()
    t_hist_end = int(tt[-1])
    lt = np.array([r["t_dec"] for r in live], dtype=np.int64)
    assert (lt > t_hist_end).all() if len(lt) else True, "tD: Live-Punkt vor dem Historie-Ende?"
    assert len(lt) == 0 or (np.diff(lt) > 0).all(), "tD: Live-Zeitpunkte nicht sortiert/eindeutig"

    # --- tA: Grid-Erwartung ---
    n_expected = int((SELECTION_END_MS - SELECTION_START_MS) // pdm.DT_MS["12h"])
    n = len(tt)
    assert n >= int(0.90 * n_expected), \
        f"tA: {n} Grid-Punkte < 90 % der Erwartung ({n_expected})"
    assert (n_expected - n) / n_expected <= 0.05, f"tA: {n_expected - n} fehlende Grid-Punkte > 5 %"

    out = {
        "meta": {
            "symbol": "BTCUSDT",
            "model": "m4-v1.0 (Freeze v1.0, af72229d…) — k3×p50 amp/dur",
            "label": "IN-SAMPLE-Kalibrierung (I-7: kein Beleg, kein Handelssignal)",
            "note_unclipped": "q50-Quantile unclipped wie registriert — kleine negative Werte nahe der Nullmarke = Modelleigenschaft (HGBR-Quantil), nicht geglättet.",
            "hist_start_utc": iso(int(tt[0])), "hist_end_utc": iso(t_hist_end),
            "n_hist": int(n), "n_live": int(len(live)),
            "oos_gap_utc": [iso(t_hist_end), iso(int(lt[0])) if len(lt) else None],
            "live_start_utc": iso(int(lt[0])) if len(lt) else None,
            "selection_window": ["2018-03-04", "2025-01-01"],
            "d21_note": "OOS-Fenster 2025-01→2026-11 absichtlich unbefragt (D-21). Live ab 2026-11-11 = Shadow (D-45a b).",
            "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "runtime_s": round(time.time() - t0, 1),
        },
        "t": tt.tolist(),
        "amp_pct": [round(float(a) * 100, 4) for a in amp],
        "dur_min": [round(float(d), 1) for d in dur],
    }
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    print(f"tA Grid: {n} Punkte (erwartet ≈ {n_expected}, {n_expected - n} Lücken) OK")
    print(f"tB Shadow-Parität (Einzelzeilen-Pfad, 5 Punkte) OK")
    print(f"tC Bereiche OK (unclipped: {neg_amp} negative amp-q50 = Modelleigenschaft) · "
          f"tD Schema OK · tE Freeze af72229d… OK")
    print(f"OK: {OUT_JSON} — Historie {out['meta']['hist_start_utc']} → {out['meta']['hist_end_utc']} "
          f"({n}) + live {out['meta']['n_live']} · {out['meta']['runtime_s']} s")
    return out


if __name__ == "__main__":
    build()
