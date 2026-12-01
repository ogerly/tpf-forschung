#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Phase D — Verteilungsvorhersage vs. Preis-Grundlinie (TPF, WP-014 §2; bindend ab 2026-11-17).

ZIEL (WP-014 §2.1, WH-001 §4.6, LTM #48): „Gegeben Zustand über alle TFs bei t: pro Skala s —
wie weit (%), wie lange (Zeit), welche Richtung bis zum nächsten signifikanten Wendepunkt, als
Verteilung." Phase D = KONTRAST-TEST: trägt der Multi-TF-Zustand ÜBER die Preis-Grundlinie hinaus?

ENTSCHEIDUNGEN (Nutzer 2026-11-17, WP-014 §4): 4.1 Quantile p10/25/50/75/90 (p50 primär) ·
4.2 M1 = Histogram-Gradienten-Quantil (einziges gezähltes Modell; M0 = M1-Familie/4 Preis-Features
= Grundlinie NICHT gezählt; M2/M3 präregistriert ausgeschlossen) · 4.3 Restweg+Restdauer gezählt
= 3 × 2 × 5 × 1 = 30 Zellen (Skala 12h) · 4.4 Grünlicht Selektionslauf (OOS = SEPARATES Grünlicht, D-21).
PRIMÄRZELLE (Claim nur hier, VOR OOS fixiert): k3 × p50 × {Restweg, Restdauer} × M1.
1h = Entwicklungsskala (NICHT gezählt, kein Claim). 4h/1d = Rahmen (nicht Teil des gezählten Laufs).

LABELS (§2.2, kanonisch F-R4-2 = kaskade_a0a.zigzag): Läufe = Beine des Zigzags auf der
VOLLSTÄNDIGEN Close-Serie der Skala (2017-08 → 2026-11, inkl. OOS); Zeile t in Lauf j:
Richtung = Lauf-Richtung · Y_amp (Restweg %) = up p_end/p_t−1 · down 1−p_end/p_t ·
Y_dur (Restdauer) = t_end−t (Minuten). Offene Beine = zensiert (n dokumentiert). Fit/Auswahl NIE auf OOS.

MERKMALE (§2.3): M0 Grundlinie (LTM #48-1, NICHT gezählt): Lauf-Alter h · Zurückstand vom
laufenden Extrem · Richtung ±1 · σ_Skala(t) (Std ddof=1 der letzten 30 Skala-Retours, kausal).
M1 getestet: S_total(t) 388 (SHA 862bcbd2…, unverändert P-1) + 3 kausale Kreuzungsalter
(Paare 2-20/5-20/9-50 auf 12h-SMA; LTM #48-2: NICHT in der Grundlinie) = 391 Features. Alles ≤ t (I-1).

METRIKEN (§2.7, kein AUC): Pinball (Primärmetrik) · Gain = Pinball(M0)−Pinball(M1) ·
Abdeckung je Jahr + je Regime (Vol-Tertile σ, Grenzen NUR aus Selektion, D-21) ·
Gebühren-Überstiegsrate am Restweg 0,4 % (D-36) · Basisraten je Richtung · Outlier-Beine separat.

KORREKTUR (§2.8, D-37 Dual-Null, Primärzelle, je Zielgröße): (1) BLOCK-NULL: Labels in Blöcken
≤ 6h (360 Master-Zeilen) im Selektionsfenster permutiert, Features bleiben, Pipeline neu → Null-Gain.
(2) GARCH-NULL: GARCH(1,1) auf 12h-Selektions-Retours (Fit-Subsample Selektionsmitte, Seed fixiert) →
synthetische 12h-Preise → Läufe/Labels/M0/Kreuzungsalter/M2-Features von Grund auf neu → Null-Gain.
Empirisches p = Anteil Null-Ziehungen mit Gain ≥ beobachtetem Gain.
Budget: 1 Ziehung = 4 ML-Refits ≈ 12 min → B_block = 20, B_garch = 10 (registriert;
Spreizung p10–p90 der Null-Gains = Null-Sensitivität, F-R4-3).

OOS (§2.9, D-21): genau 1×, 2025-01-01 → Datenende, ein Pass über alle Zellen, Claim nur Primärzelle,
SEPARATES Grünlicht — Modus `--oos` (in diesem Standardlauf NICHT aufgerufen).

DETERMINISTISCH: OMP=1, Seed 42, kein RNG im Datenpfad; Self-Tests (inkl. Anker k3: 12h 208 · 1h 2109
aus D-38 v3, SHA 6ac72d18…) + Determinismus-Check.
IN : data/BTCUSDT_{1h,12h}.npy · out/m2/S_total.npy (SHA 862bcbd2…) + times.npy ·
     out/phase_c/testfamily_registry.json (FIXIERT Phase D)
OUT: out/phase_d/phase_d_report.json + phase_d_summary.md (In-Sample, KANONISCH) +
     phase_d_oos_report.json + phase_d_oos_summary.md (OOS-Pass, D-21 genau 1×; separate Artefakte)
     (+ phase_d_report_live.json / phase_d_oos_live.json = Live-Checkpoint pro Stufe/Ziehung, GL-001)

Asset-Parameterisierung (WP-015 §4.3, Default = BTC → Verhalten unverändert):
  TPF_SYMBOL        Daten-Symbol (Default BTCUSDT)
  TPF_M2_OUT        M2-Input-Dir (Default out/m2; ETH: out/eth_m2)
  TPF_PHASE_D_OUT   Ausgabe-Dir (Default out/phase_d; Phase E/ETH: out/phase_e)
  TPF_PHASE_C_OUT   Registry-Input (Default out/phase_c; Phase E/ETH: out/phase_e)
  Anker t8 (D-38) + t9/t9b (exakte BTC-Matrixwerte) gelten NUR für BTCUSDT.
"""
import gc
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
TPF_ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
TOOLS_DIR = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, TOOLS_DIR)
from kaskade_a0a import zigzag, SEL_START, SEL_END, fit_garch11, sim_garch11  # noqa: E402  (kanonisch, F-R4-2)
from m2_features import (  # noqa: E402
    resample_completed, sma, tf_feature_block, DT_MS, ORDER, WARMUP, N_FEAT_TF,
)

DATA = os.path.join(TPF_ROOT, "data")
M2 = os.path.join(TPF_ROOT, "out", "m2")
OUT = os.path.join(TPF_ROOT, "out", "phase_d")
# Asset-Parameterisierung (WP-015 §4.3): Env-Overrides, Default = BTC → Verhalten unverändert.
#   TPF_SYMBOL        Daten-Symbol (Default BTCUSDT)
#   TPF_M2_OUT        M2-Input-Dir (Default out/m2; ETH: out/eth_m2)
#   TPF_PHASE_D_OUT   Ausgabe-Dir (Default out/phase_d; Phase E/ETH: out/phase_e)
#   TPF_PHASE_C_OUT   Registry-Input (Default out/phase_c; Phase E/ETH: out/phase_e)
SYMBOL = os.environ.get("TPF_SYMBOL", "BTCUSDT")
M2 = os.environ.get("TPF_M2_OUT", M2)
OUT = os.environ.get("TPF_PHASE_D_OUT", OUT)
PHASE_C_OUT = os.environ.get("TPF_PHASE_C_OUT", os.path.join(TPF_ROOT, "out", "phase_c"))

# ------------------------------------------------------------------- Konstanten (präregistriert)
SEED = 42
# 4.1 (a) = p10/p25/p50/p75/p90 (Default, BTC-Verhalten unverändert);
# Phase E (WP-015 E.3, Nutzer 2026-11-20): PHASE_D_QUANTILES=0.50 → Kern-Grid 6 Zellen (nur p50 gezählt)
QUANTILES = tuple(float(x) for x in os.environ.get("PHASE_D_QUANTILES", "0.10,0.25,0.50,0.75,0.90").split(","))
Q_PRIMARY = 0.50
assert Q_PRIMARY in QUANTILES, "Q_PRIMARY muss im QUANTILES-Grid sein"
K_LIST = (1, 2, 3)
K_PRIMARY = 3
TARGETS = ("amp", "dur")                         # 4.3 (a): beide gezählt
FEE = 0.004                                      # D-36
MAIN_SCALE = "12h"                               # WP-013 §4 (a)
DEV_SCALE = "1h"                                 # WP-013 §3.4 (nicht gezählt)
SIG_LOOKBACK = 30                                # letzte 30 Skala-Retours (D-16-Konvention)
PAIRS_12H = [(2, 20), (5, 20), (9, 50)]          # D-39 Start-Familie auf 12h
H_MS = 3_600_000
ONE_M_MS = 60_000
BLOCK_MS = 6 * H_MS
BLOCK_ROWS = int(BLOCK_MS / ONE_M_MS)            # 360 Master-Zeilen pro Null-Block
B_BLOCK = int(os.environ.get("PHASE_D_B_BLOCK", "20"))
B_GARCH = int(os.environ.get("PHASE_D_B_GARCH", "10"))
GARCH_FIT_N = 100_000
HGBR_KW = dict(max_iter=100, max_leaf_nodes=31, max_bins=255, random_state=SEED,
               early_stopping=False)             # 4.2 (a) — fixiert
OUTLIER_AMP_QUANTILE = 99                        # Phase-C-Regel (Amp > p99 ODER Dauer > 3× Median)
OUTLIER_DUR_MULT = 3.0

# Anker (registrierte D-38-Werte, k3, Selektion — d38_eval_report_v3.json, SHA 6ac72d18…)
D38_ANCHOR_K3 = {"12h": 208, "1h": 2109}

MODE = os.environ.get("PHASE_D_MODE", "full")    # full | dev | selection | nulls | quick | oos
if MODE == "quick":
    B_BLOCK = min(B_BLOCK, 2)
    B_GARCH = min(B_GARCH, 1)

# ------------------------------------------------------------------- Self-Test-Rahmen
_ST = []
def st(name, cond, detail=""):
    _ST.append({"name": name, "ok": bool(cond), "detail": detail})
    if not cond:
        print(f"  [SELFTEST FAIL] {name}: {detail}", flush=True)

def st_summary():
    n_ok = sum(1 for s in _ST if s["ok"])
    return {"n_ok": n_ok, "n_total": len(_ST), "all_ok": n_ok == len(_ST), "details": _ST}

# ------------------------------------------------------------------- Basis-Helfer
def fmt_utc(ms):
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M")

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def load_scale(tf):
    d = np.load(os.path.join(DATA, f"{SYMBOL}_{tf}.npy"))
    return d[:, 0].astype(np.int64), d[:, 1].astype(np.float64)

def sigma_sel_of(tf):
    """σ_sel = Std der Selektions-Retours (ddof=1) — kanonisch F-R4-2."""
    tt, cc = load_scale(tf)
    m_sel = (tt[1:] >= SEL_START) & (tt[:-1] < SEL_END)
    return float(np.std(cc[1:][m_sel] / cc[:-1][m_sel] - 1.0, ddof=1))

_YEAR_STARTS = np.array([int(datetime(y, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)
                         for y in range(2017, 2029)], dtype=np.int64)

def year_of(t_ms):
    return np.searchsorted(_YEAR_STARTS, t_ms, side="right") - 1 + 2017

def pinball(y, yq, q):
    """Pinball-Loss (quantiles loss): max(q·(y−ŷ), (q−1)·(y−ŷ)), gemittelt."""
    e = np.asarray(y, dtype=np.float64) - np.asarray(yq, dtype=np.float64)
    return float(np.maximum(q * e, (q - 1.0) * e).mean())

def make_model(q):
    return HistGradientBoostingRegressor(loss="quantile", quantile=q, **HGBR_KW)

def sigma_series(t_rows, T, C, dt_ms, lookback=SIG_LOOKBACK):
    """Causal σ: Std (ddof=1) der letzten `lookback` Retours der letzten UM t ABGESCHLOSSENEN
    Skala-Kerze (Open T[i]+dt ≤ t). Vektoriert via Präfixsummen (Prüfstein t5)."""
    rets = C[1:] / C[:-1] - 1.0
    r2 = rets * rets
    S1 = np.empty(len(rets) + 1); S1[0] = 0.0; np.cumsum(rets, out=S1[1:])
    S2 = np.empty(len(rets) + 1); S2[0] = 0.0; np.cumsum(r2, out=S2[1:])
    i = np.searchsorted(T, t_rows - dt_ms, side="right") - 1
    out = np.full(len(t_rows), np.nan, dtype=np.float64)
    m = i >= lookback
    a = i[m]
    s1 = S1[a] - S1[a - lookback]
    s2 = S2[a] - S2[a - lookback]
    var = (s2 - s1 * s1 / lookback) / (lookback - 1)
    out[m] = np.sqrt(np.maximum(var, 0.0))
    return out

def crossing_ages(t_rows, T, C, pair, dt_ms):
    """Kausales Kreuzungsalter (Stunden): Zeit seit letztem Vorzeichenwechsel von (MA_a − MA_b);
    Wissenszeitpunkt = Kerzen-Open + dt (M2-Konvention). NaN vor der ersten Kreuzung
    (HGBR behandelt NaN nativ)."""
    ma_a = sma(C, pair[0]); ma_b = sma(C, pair[1])
    valid = np.isfinite(ma_a) & np.isfinite(ma_b)
    d = ma_a - ma_b
    s = (d > 0).astype(np.int8)
    ch = np.where(valid[1:] & valid[:-1] & (s[1:] != s[:-1]))[0] + 1
    if len(ch) == 0:
        return np.full(len(t_rows), np.nan, dtype=np.float64)
    x = (T[ch] + dt_ms).astype(np.int64)
    j = np.searchsorted(x, t_rows, side="right") - 1
    out = np.full(len(t_rows), np.nan, dtype=np.float64)
    m = j >= 0
    out[m] = (t_rows[m].astype(np.float64) - x[j[m]].astype(np.float64)) / H_MS
    return out

def zigzag_confirm(c, frac):
    """D-53 (WP-022): Online-Zigzag MIT Bestätigungsindizes — identische Pivot-Sequenz wie
    zigzag() (identische Schwellen-Semantik), plus tp_confirm = Index der k×σ-Gegenbewegung
    (die Bestätigungsbar, die zigzag() verwirft — Audit WP-020 §5, kaskade_a0a.py:156/161).
    Rückgabe (tp_idx, tp_dir, tp_confirm_idx)."""
    tp_i, tp_d, tp_c = [], [], []
    extreme = c[0]; extreme_i = 0; direction = 0
    for i in range(1, len(c)):
        p = c[i]
        rel = (p - extreme) / extreme
        if direction == 0:
            if rel >= frac:
                direction = 1; extreme = p; extreme_i = i
            elif rel <= -frac:
                direction = -1; extreme = p; extreme_i = i
        elif direction == 1:
            if p > extreme:
                extreme = p; extreme_i = i
            elif (extreme - p) / extreme >= frac:
                tp_i.append(extreme_i); tp_d.append(+1); tp_c.append(i)
                direction = -1; extreme = p; extreme_i = i
        else:
            if p < extreme:
                extreme = p; extreme_i = i
            elif (p - extreme) / extreme >= frac:
                tp_i.append(extreme_i); tp_d.append(-1); tp_c.append(i)
                direction = 1; extreme = p; extreme_i = i
    return (np.array(tp_i, dtype=np.int64), np.array(tp_d, dtype=np.int8),
            np.array(tp_c, dtype=np.int64))

def m0_causal_features(t_rows, p_rows, tt, cc, dt, frac):
    """KAUSALE M0-Merkmale (D-53, WP-022): Richtung/Lauf-Alter/Zurückstand aus dem Online-
    Zustand — ein Pivot ist erst ab seiner Bestätigungszeit (k×σ-Gegenbewegung) wirksam.
    Vor dem 1. bestätigten Pivot: NaN (HGBR-nativ). Pivot-Identität vs. kanonischem zigzag
    wird geassert (kein Struktur-Drift). Returns (n,3) [Alter h, Zurückstand, Richtung] + Diagnose.
    t_rows/p_rows = Datensatz-Zeilen (Master-Raster); tt/cc/dt = Skala-Serie (12h)."""
    tp_i, tp_d, tp_c = zigzag_confirm(cc, frac)
    zi, zd = zigzag(cc, frac)
    assert np.array_equal(tp_i, zi) and np.array_equal(tp_d, zd), \
        "D-53-Verstoß: Pivot-Sequenz des Online-Zigzags ≠ kanonischer Zigzag"
    out = np.full((len(t_rows), 3), np.nan, dtype=np.float32)
    if len(tp_c) == 0:
        return out, {"n_nan": int(len(t_rows)), "n_pivots": 0, "first_confirm_utc": None}
    m = np.searchsorted(tt[tp_c] + dt, t_rows, side="right") - 1   # letzter Pivot mit Wissenszeit ≤ t (Open+dt)
    valid = m >= 0
    mi = m[valid]
    te = tt[tp_i[mi]]                                          # Extremzeit des bestätigten Pivots
    out[valid, 0] = (t_rows[valid] - te) / H_MS                # Lauf-Alter ab Extremzeit
    out[valid, 2] = np.where(tp_d[mi] == -1, 1.0, -1.0)        # Tief → Bein aufwärts
    # Zurückstand: laufendes Extrem SEIT DER EXTREMZEIT (kausal über Skala-Kerzen ≤ t)
    last_closed = np.searchsorted(tt, t_rows[valid] - dt, side="right") - 1   # M2-Konvention
    p_rows64 = np.asarray(p_rows, dtype=np.float64)
    for g in np.unique(mi):                                    # ~#Pivots (klein)
        idx = np.where(valid & (mi == g))[0]
        a_g = int(tp_i[g])
        cum = np.minimum.accumulate(cc[a_g:]) if tp_d[g] == +1 else np.maximum.accumulate(cc[a_g:])
        bars = last_closed[idx]
        bars_ok = np.clip(bars - a_g, 0, len(cum) - 1)
        ext = cum[bars_ok]
        seg = p_rows64[idx]
        if tp_d[g] == +1:                                      # Hoch → abwärts
            out[idx, 1] = 1.0 - ext / seg
        else:                                                  # Tief → aufwärts
            out[idx, 1] = 1.0 - seg / ext
    diag = {"n_nan": int((~valid).sum()), "n_pivots": int(len(tp_c)),
            "first_confirm_utc": fmt_utc(tt[tp_c[0]]) if len(tp_c) else None}
    return out, diag

# ------------------------------------------------------------------- Läufe + Labels + M0
def build_dataset_core(tt, cc, dt, frac, t_rows, price_master):
    """Gemeinsamer (deterministischer) Builder: Läufe = Beine des Zigzags auf der VOLLSTÄNDIGEN
    Serie (tt/cc), Zeilen = Master-Zeilen t in [t0, t1), Labels Y_amp/Y_dur, M0-Features (4).
    tt/cc = Skala-Serie · price_master = Preis auf dem Master-Raster (real: S[:,0], synthetisch: s1)
    · frac = k×σ_sel (Schwelle). Returns Dict; selektions- und OOS-Zeilen getrennt (D-21)."""
    tp_i, tp_d = zigzag(cc, frac)
    n = len(tp_i)
    legs = []
    for j in range(n - 1):
        up = (tp_d[j] == -1) and (tp_d[j + 1] == 1)
        down = (tp_d[j] == 1) and (tp_d[j + 1] == -1)
        assert up != down, f"abwechselnde Richtung verletzt (TP {j}, {j + 1})"
        p0 = float(cc[tp_i[j]]); p1 = float(cc[tp_i[j + 1]])
        t0 = int(tt[tp_i[j]]); t1 = int(tt[tp_i[j + 1]])
        legs.append({"j": j, "dir": 1 if up else -1, "t0": t0, "t1": t1, "p0": p0, "p1": p1,
                     "amp": abs(p1 / p0 - 1.0), "dur_h": (t1 - t0) / H_MS})

    row_idx = []
    for L in legs:
        i0 = int(np.searchsorted(t_rows, L["t0"], side="left"))
        i1 = int(np.searchsorted(t_rows, L["t1"], side="left"))
        if i1 > i0:
            row_idx.append((i0, i1, L))

    if row_idx:
        rows = np.concatenate([np.arange(a, b) for a, b, _ in row_idx]).astype(np.int64)
    else:
        rows = np.array([], dtype=np.int64)
    t_all = t_rows[rows]
    p_all = np.asarray(price_master[rows], dtype=np.float64)
    n_all = len(rows)
    sel_m = t_all < SEL_END
    oos_m = ~sel_m

    dir_all = np.empty(n_all)
    y_amp_all = np.empty(n_all)
    y_dur_all = np.empty(n_all)
    leg_id = np.empty(n_all, dtype=np.int64)
    pos = 0
    for (a, b, L) in row_idx:
        seg = np.arange(a, b)
        ns = len(seg)
        t_seg = t_rows[seg]
        p_seg = p_all[pos:pos + ns]
        dir_all[pos:pos + ns] = L["dir"]
        if L["dir"] == 1:
            y_amp_all[pos:pos + ns] = L["p1"] / p_seg - 1.0
        else:
            y_amp_all[pos:pos + ns] = 1.0 - L["p1"] / p_seg
        y_dur_all[pos:pos + ns] = (L["t1"] - t_seg) / ONE_M_MS
        leg_id[pos:pos + ns] = L["j"]
        pos += ns

    # M0 (4): KAUSAL (D-53, WP-022/Defekt-Korrektur D-46): Lauf-Alter h · Zurückstand vom
    # laufenden Extrem (Reset an Extremzeit des bestätigten Pivots) · Richtung (erst ab
    # Bestätigungszeit) · σ_Skala (unverändert kausal). NaN vor erstem bestätigten Pivot.
    m0 = np.zeros((n_all, 4), dtype=np.float32)
    if n_all:
        m0[:, 3] = sigma_series(t_all, tt, cc, dt).astype(np.float32)
        m0c, m0_diag = m0_causal_features(t_all, p_all, tt, cc, dt, frac)
        m0[:, 0:3] = m0c
        print(f"  [M0-kausal] {m0_diag}", flush=True)
    else:
        m0_diag = {"n_nan": 0, "n_pivots": 0, "first_confirm_utc": None}

    n_open = {"leading": int(np.searchsorted(t_rows, legs[0]["t0"], side="left")) if legs else len(t_rows),
              "trailing": int(len(t_rows) - np.searchsorted(t_rows, legs[-1]["t1"], side="left")) if legs else len(t_rows)}

    return {"legs": legs, "row_idx": row_idx, "rows": rows, "t_all": t_all, "p_all": p_all,
            "sel_m": sel_m, "oos_m": oos_m, "n_sel": int(sel_m.sum()), "n_oos": int(oos_m.sum()),
            "n_tps": n, "n_legs": len(legs), "frac": float(frac),
            "y_amp": y_amp_all, "y_dur": y_dur_all, "dir_all": dir_all, "leg_id": leg_id,
            "m0": m0, "n_open": n_open}

def build_dataset(tf, k, t_rows, S):
    """Real: Skala-Serie aus data/ + Preis = S[:, 0]; Schwelle k × σ_sel (kanonisch F-R4-2)."""
    tt, cc = load_scale(tf)
    sd = sigma_sel_of(tf)
    ds = build_dataset_core(tt, cc, DT_MS[tf], k * sd, t_rows, S[:, 0])
    ds["sigma_sel"] = sd
    ya = ds["y_amp"][ds["sel_m"]]
    yd = ds["y_dur"][ds["sel_m"]]
    du = ds["dir_all"][ds["sel_m"]]
    ds["fee_share_sel"] = float((ya > FEE).mean()) if len(ya) else None
    ds["base_rate"] = {
        "share_up_rows": float((du > 0).mean()) if len(du) else None,
        "mean_amp_up": float(ya[du > 0].mean()) if (du > 0).any() else None,
        "mean_amp_down": float(ya[du < 0].mean()) if (du < 0).any() else None,
        "mean_dur_h_up": float(yd[du > 0].mean() / 60.0) if (du > 0).any() else None,
        "mean_dur_h_down": float(yd[du < 0].mean() / 60.0) if (du < 0).any() else None,
    }
    amps = np.array([L["amp"] for L in ds["legs"]]); durs = np.array([L["dur_h"] for L in ds["legs"]])
    if len(amps):
        p99 = float(np.percentile(amps, OUTLIER_AMP_QUANTILE))
        med = float(np.median(durs))
        out_legs = sorted(L["j"] for L in ds["legs"] if L["amp"] > p99 or L["dur_h"] > OUTLIER_DUR_MULT * med)
        lid_sel = ds["leg_id"][ds["sel_m"]]
        ds["outliers"] = {
            "rule": f"Amp > p{OUTLIER_AMP_QUANTILE} ({p99 * 100:.2f} %) ODER Dauer > {OUTLIER_DUR_MULT}× Median ({med:.1f} h) — Phase-C-Regel",
            "n_outlier_legs": len(out_legs), "out_legs": out_legs,
            "sel_row_share": float(np.isin(lid_sel, out_legs).mean()) if len(lid_sel) else 0.0,
        }
    else:
        ds["outliers"] = {"n_outlier_legs": 0, "out_legs": [], "sel_row_share": 0.0}
    return ds

def m1_features(rows, t_sel, S, T12, C12):
    """M1 = S_total (388) + 3 kausale Kreuzungsalter (12h-Paare) = 391 Features (WP-014 §2.3)."""
    X = np.empty((len(rows), 388 + len(PAIRS_12H)), dtype=np.float32)
    X[:, :388] = S[rows]
    for c, pr in enumerate(PAIRS_12H):
        X[:, 388 + c] = crossing_ages(t_sel, T12, C12, pr, DT_MS["12h"]).astype(np.float32)
    return X

def syn_s_total(t1, s1, expect_rows=None):
    """M2-Assembly (GLEICHER Codepfad wie m2_features.main) auf synthetischer 1m-Serie s1
    (GARCH-Null: Multi-TF-Zustand von Grund auf neu, WP-014 §2.8). Returns (S_syn, idx)."""
    N = len(t1)
    pos_all = {}
    for tf in ORDER:
        T, C = resample_completed(t1, s1, DT_MS[tf])
        pos = np.searchsorted(T, t1 - DT_MS[tf], side="right") - 1
        pos_all[tf] = (T, C, pos)
    valid = np.all([pos >= WARMUP for (_, _, pos) in pos_all.values()], axis=0)
    idx = np.where(valid)[0]
    M = int(idx.size)
    if expect_rows is not None:
        assert M == expect_rows, f"synthetische Master-Zeilen {M} != erwartet {expect_rows}"
    out = np.empty((M, 1 + 9 * N_FEAT_TF), dtype=np.float32)
    pos_price = np.clip(np.searchsorted(t1, t1[idx] - ONE_M_MS, side="right") - 1, 0, N - 1)
    out[:, 0] = s1[pos_price].astype(np.float32)
    col = 1
    for tf in ORDER:
        T, C, pos = pos_all[tf]
        block = tf_feature_block(C, DT_MS[tf] / 3_600_000)
        out[:, col:col + N_FEAT_TF] = block[np.clip(pos[idx], 0, len(block) - 1)]
        col += N_FEAT_TF
    return out, idx

# ------------------------------------------------------------------- Self-Tests
def self_tests(t_rows, S):
    print("\n=== Self-Tests ===", flush=True)
    # t1: zigzag-Bekanntwert (identisch phase_c t1)
    c = np.array([100.0, 110.0, 120.0, 105.0, 95.0, 100.0])
    tp_i, tp_d = zigzag(c, 0.05)
    st("t1_zigzag_known", list(tp_i) == [2, 4] and list(tp_d) == [1, -1], f"{list(tp_i)}/{list(tp_d)}")

    # t2: Pinball-Bekanntwerte
    # q=0.5 → Pinball = MAE/2: MAE([1,3] vs [2,2]) = 1.0 → Pinball = 0.5
    st("t2_pinball_p50", abs(pinball([1.0, 3.0], [2.0, 2.0], 0.5) - 0.5) < 1e-12,
       f"{pinball([1.0, 3.0], [2.0, 2.0], 0.5)}")
    st("t2b_pinball_p90_over", abs(pinball([1.0], [0.5], 0.9) - 0.45) < 1e-12,
       f"{pinball([1.0], [0.5], 0.9)}")
    st("t2c_pinball_under", abs(pinball([0.0], [1.0], 0.9) - 0.1) < 1e-12,
       f"{pinball([0.0], [1.0], 0.9)}")

    # t3: Label-Formeln (Restweg/Restdauer)
    st("t3_label_amp", abs((120.0 / 110.0 - 1.0) - (120 / 110 - 1)) < 1e-12
       and abs((1.0 - 100.0 / 90.0) - (1 - 100 / 90)) < 1e-12, "up p_end/p_t−1 · down 1−p_end/p_t")
    dur = (4 * H_MS - np.array([H_MS, 2 * H_MS])) / ONE_M_MS
    st("t3b_label_dur", list(dur) == [3 * 60, 2 * 60], f"{list(dur)}")

    # t4: Kreuzungsalter (synthetische Serie: MA2−MA20 wird exakt bei Bar 100 positiv)
    T12t = np.arange(300) * DT_MS["12h"]
    C12t = np.concatenate([np.full(100, 100.0), 100.0 + 10.0 * np.arange(1, 201)])
    ag = crossing_ages(np.array([T12t[100] + DT_MS["12h"] + 3 * H_MS]), T12t, C12t, (2, 20), DT_MS["12h"])
    st("t4_crossing_age", abs(ag[0] - 3.0) < 1e-9, f"{ag[0]}")
    ag0 = crossing_ages(np.array([T12t[100] + DT_MS["12h"]]), T12t, C12t, (2, 20), DT_MS["12h"])
    st("t4b_crossing_age_zero", abs(ag0[0]) < 1e-9, f"{ag0[0]}")
    agn = crossing_ages(np.array([T12t[99] + DT_MS["12h"]]), T12t, C12t, (2, 20), DT_MS["12h"])
    st("t4c_crossing_nan", bool(np.isnan(agn[0])), f"{agn[0]}")

    # t5: σ_Serie (bekannte Returns)
    n5 = 60
    rets5 = np.array([0.01 if i % 2 == 0 else -0.01 for i in range(1, n5)])
    C5 = 100.0 * np.concatenate([[1.0], np.cumprod(1.0 + rets5)])   # rekursiv via cumprod (kein np.empty-Lese-Bug)
    T5 = np.arange(n5) * DT_MS["12h"]
    t_q = T5[40] + DT_MS["12h"] + H_MS          # Kerze 40 abgeschlossen, 1 h später
    want5 = float(np.std(rets5[10:40], ddof=1))  # letzte 30 Retours endend bei Bar 40
    got5 = sigma_series(np.array([t_q]), T5, C5, DT_MS["12h"])
    st("t5_sigma", abs(got5[0] - want5) < 1e-9, f"{got5[0]} vs {want5}")
    got5b = sigma_series(np.array([T5[10] + DT_MS["12h"]]), T5, C5, DT_MS["12h"])
    st("t5b_sigma_nan", bool(np.isnan(got5b[0])), f"{got5b[0]}")

    # t6: M0-Zurückstand (accumulate-Logik, up und down) — Formeln unverändert gültig
    p = np.array([100.0, 110.0, 105.0, 120.0])
    run = np.maximum.accumulate(p); dd_up = 1.0 - p / run
    st("t6_dd_up", bool(np.allclose(dd_up, [0, 0, 1 - 105 / 110, 0])), f"{list(dd_up)}")
    p2 = np.array([100.0, 90.0, 95.0, 80.0])
    run2 = np.minimum.accumulate(p2); dd_dn = 1.0 - run2 / p2
    st("t6b_dd_dn", bool(np.allclose(dd_dn, [0, 0, 1 - 90 / 95, 0])), f"{list(dd_dn)}")

    # t6c: D-53 zigzag_confirm — identische Pivots + Bestätigungsbar (bekannte Serie t1)
    zi6, zd6, zc6 = zigzag_confirm(c, 0.05)          # c = [100,110,120,105,95,100]
    st("t6c_confirm_pivots", list(zi6) == [2, 4] and list(zd6) == [1, -1],
       f"pivots {list(zi6)}/{list(zd6)}")
    st("t6d_confirm_bars", list(zc6) == [3, 5],
       f"Bestätigung: Hoch 120 @bar3 ((120−105)/120=0,125≥0,05); Tief 95 @bar5 ((100−95)/95≈0,053)")

    # t6e: D-53 KAUSALITÄT — M0-Features bei t invariant gegen Zukunfts-Daten
    T6 = np.arange(200) * DT_MS["12h"]
    C6 = np.concatenate([c, np.full(194 - len(c), 100.0) + 0.5 * np.arange(194 - len(c))])
    C6_long = C6 * 1.0; C6_long[100:] = C6_long[100] * (1.0 + 0.01 * np.arange(94))  # starke Zukunftsbewegung
    t_q6 = np.array([T6[4] + DT_MS["12h"]])          # Zeile bei Bar-4-Open+dt
    p_q6 = np.array([104.0])
    a1, _ = m0_causal_features(t_q6, p_q6, T6, C6, DT_MS["12h"], 0.05)
    a2, _ = m0_causal_features(t_q6, p_q6, T6, C6_long, DT_MS["12h"], 0.05)
    st("t6e_causality_invariant", bool(np.array_equal(a1, a2)),
       f"Features bei t identisch auf kurzer/langer Serie: {a1.tolist()} vs {a2.tolist()}")
    st("t6f_causal_dir_known", abs(a1[0, 2] - (-1.0)) < 1e-9 and abs(a1[0, 0] - 36.0) < 1e-9,
       f"Richtung nach Bestätigung des Hochs = −1 (nicht +1 wie leaky), Alter = t−Extremzeit = 3 Bars = 36 h: "
       f"dir={a1[0, 2]}, age={a1[0, 0]}")
    st("t6g_causal_nan_before_first", bool(np.isnan(m0_causal_features(
        np.array([T6[2] + DT_MS["12h"]]), np.array([101.0]), T6, C6, DT_MS["12h"], 0.05)[0][0, 2])),
       "vor erster Bestätigung (bar 3) = NaN")

    # t7: Block-Permutation (Multimenge identisch, Blöcke bleiben zusammen)
    n7 = 1000; BR7 = 100
    rng7 = np.random.default_rng(0)
    starts7 = list(np.arange(0, n7, BR7))
    blocks7 = [np.arange(s, min(s + BR7, n7)) for s in starts7]
    rng7.shuffle(blocks7)
    perm7 = np.concatenate(blocks7)
    ok7 = len(perm7) == n7 and bool(np.array_equal(np.sort(perm7), np.arange(n7)))
    for b7 in blocks7:
        posb = int(np.where(perm7 == b7[0])[0][0])
        ok7 = ok7 and bool(np.array_equal(perm7[posb:posb + len(b7)], b7))
    st("t7_perm_blocks", ok7, "Länge/Multimenge/Block-Kontiguität")

    # t8: Anker k3 (Vollspan-Zigzag, Selektionszählung) gegen registrierte D-38-Werte
    #     — BTC-spezifisch (d38_eval_report_v3.json, SHA 6ac72d18…); andere Assets: kein Anker
    if SYMBOL == "BTCUSDT":
        for tf8, anchor8 in D38_ANCHOR_K3.items():
            tt8, cc8 = load_scale(tf8)
            sd8 = sigma_sel_of(tf8)
            ti8, _ = zigzag(cc8, 3 * sd8)
            n8 = int(np.sum((tt8[ti8] >= SEL_START) & (tt8[ti8] < SEL_END)))
            st(f"t8_anchor_k3_{tf8}", n8 == anchor8, f"erwartet {anchor8}, beobachtet {n8}")

    # t9: Matrix-Plausibilität (Shape, Start, Stichprobe endlich)
    #     BTC: exakte kanonische Werte (WP-014); andere Assets: generische Plausibilität
    if SYMBOL == "BTCUSDT":
        st("t9_matrix_rows", t_rows.shape[0] == 4_554_937, f"{t_rows.shape[0]}")
        st("t9b_matrix_start", int(t_rows[0]) == 1_520_726_400_000, fmt_utc(int(t_rows[0])))
    else:
        st("t9_matrix_rows", t_rows.shape[0] > 0 and t_rows.shape[0] == S.shape[0],
           f"t_rows={t_rows.shape[0]} vs S={S.shape[0]}")
        st("t9b_matrix_start", int(t_rows[0]) >= 1_514_761_600_000, fmt_utc(int(t_rows[0])))  # 2018-01-01
    rng9 = np.random.default_rng(42)
    samp9 = rng9.choice(len(t_rows), size=10_000, replace=False)
    st("t9c_matrix_finite", bool(np.isfinite(S[samp9]).all()), "10k Stichprobe-Zeilen alle endlich")

    # t10: Signal-Recovery (Kontrast funktioniert: M1 mit informativem Extra-Feature > M0)
    rng10 = np.random.default_rng(7)
    n10 = 200_000
    x0 = rng10.normal(size=(n10, 4))
    x1e = rng10.normal(size=(n10, 1))
    y10 = (5.0 * x1e[:, 0] + 0.2 * x0[:, 2] + 0.5 * rng10.normal(size=n10)).astype(np.float32)
    kw10 = dict(max_iter=20, max_leaf_nodes=15, max_bins=64, random_state=SEED, early_stopping=False)
    m0t = HistGradientBoostingRegressor(loss="quantile", quantile=0.5, **kw10)
    m1t = HistGradientBoostingRegressor(loss="quantile", quantile=0.5, **kw10)
    m0t.fit(x0, y10); m1t.fit(np.hstack([x0, x1e]).astype(np.float32), y10)
    g10 = pinball(y10, m0t.predict(x0), 0.5) - pinball(y10, m1t.predict(np.hstack([x0, x1e])), 0.5)
    st("t10_gain_positive", g10 > 0, f"gain = {g10:.5f}")

    # t11: GARCH-Fit/Simulation auf 12h-Selektions-Retours
    tt11, cc11 = load_scale("12h")
    rets11 = cc11[1:] / cc11[:-1] - 1.0
    i0 = int(np.searchsorted(tt11, (SEL_START + SEL_END) // 2, side="left"))
    w11, a11, b11 = fit_garch11(rets11[max(0, i0 - GARCH_FIT_N):i0])
    st("t11_garch_params", w11 > 0 and 0 < a11 < 1 and 0 < b11 < 1 and a11 + b11 < 0.999,
       f"w={w11:.2e} a={a11:.3f} b={b11:.3f}")
    r11 = sim_garch11(500, w11, a11, b11, np.random.default_rng(SEED))
    st("t11b_garch_sim", len(r11) == 500 and bool(np.isfinite(r11).all()) and abs(float(r11.mean())) < 0.02,
       f"mean={float(r11.mean()):.4f}")

    # t12: Determinismus des Dataset-Builders (12h k3, zwei Läufe bit-identisch)
    d12a = build_dataset(MAIN_SCALE, 3, t_rows, S)
    d12b = build_dataset(MAIN_SCALE, 3, t_rows, S)
    st("t12_determinism",
       d12a["n_sel"] == d12b["n_sel"]
       and bool(np.array_equal(d12a["y_amp"][d12a["sel_m"]], d12b["y_amp"][d12b["sel_m"]]))
       and bool(np.array_equal(d12a["m0"][d12a["sel_m"]], d12b["m0"][d12b["sel_m"]])),
       f"n_sel={d12a['n_sel']}")
    print(f"Self-Tests: {st_summary()['n_ok']}/{len(_ST)}", flush=True)
    return st_summary()

# ------------------------------------------------------------------- Zellen
def fit_cell(X0, X1, y, q, keep_models=False):
    """Eine Zelle: M1 (391 Features) + M0 (4 Preis-Features), gleiche Modell-Familie (4.2).
    JE MODELL genau 1 Fit (Determinismus + Compute-Budget). Returns inkl. pred1 (für
    Abdeckung je Jahr/Regime) und — bei keep_models — die Modelle (Nulls/Outlier-Split)."""
    t_f = time.time()
    m1 = make_model(q).fit(X1, y)
    pred1 = m1.predict(X1)
    p1 = pinball(y, pred1, q)
    m0 = make_model(q).fit(X0, y)
    p0 = pinball(y, m0.predict(X0), q)
    out = {"pinball_m1": p1, "pinball_m0": p0, "gain": p0 - p1,
           "coverage_overall": float((y <= pred1).mean()), "fit_s": round(time.time() - t_f, 1),
           "pred1": pred1}
    if keep_models:
        out["models"] = (m0, m1)
    return out

def run_dev(t_rows, S, T12, C12):
    """1h = Entwicklungsskala (Pipeline-Debug; NICHT gezählt, kein Claim — WP-013 §3.4).
    k3 × p50 × {amp, dur} × {M0, M1} = 4 Fits."""
    print(f"\n=== DEV 1h (k3, p50, amp+dur, M0+M1) — nicht gezählt ===", flush=True)
    t0 = time.time()
    ds = build_dataset(DEV_SCALE, K_PRIMARY, t_rows, S)
    rs = ds["rows"][ds["sel_m"]]
    t_sel = ds["t_all"][ds["sel_m"]]
    X1 = m1_features(rs, t_sel, S, T12, C12)
    X0 = ds["m0"][ds["sel_m"]]
    years = year_of(t_sel)
    res = {"n_tps": ds["n_tps"], "n_legs": ds["n_legs"], "n_sel_rows": int(ds["n_sel"]),
           "n_open": ds["n_open"], "cells": {}}
    for tgt, y in (("amp", ds["y_amp"][ds["sel_m"]]), ("dur", ds["y_dur"][ds["sel_m"]])):
        c = fit_cell(X0, X1, y, Q_PRIMARY)
        pred1 = c.pop("pred1")
        cov_y = {}   # Abdeckung je Jahr (Transferfähigkeit 1h → 12h = Prüffrage, WP-014 §2.10)
        for yr in range(2018, 2025):
            m_y = years == yr
            if m_y.any():
                cov_y[str(yr)] = float((y[m_y] <= pred1[m_y]).mean())
        c["coverage_per_year"] = cov_y
        c["primary"] = False
        res["cells"][f"{tgt}_q50"] = c
        print(f"  1h {tgt}: pinball M1={c['pinball_m1']:.5f} M0={c['pinball_m0']:.5f} "
              f"gain={c['gain']:+.5f} cov={c['coverage_overall']:.3f}", flush=True)
    res["elapsed_s"] = round(time.time() - t0, 1)
    del X1, X0
    gc.collect()
    return res

def run_selection(t_rows, S, T12, C12):
    """SELEKTIONSLAUF (OOS AUSGESCHLOSSEN, D-21): 12h × k (1/2/3) × {amp,dur} × 5 Quantile × M1
    = 30 gezählte Zellen (+15 M0-Grundlinien, nicht gezählt). Primärzelle k3×p50 = Claim-fähig.
    Returns (report_dict, prim_models)."""
    out = {}
    prim_models = {}
    for k in K_LIST:
        print(f"\n=== SELECTION 12h k{k} ({2 * len(QUANTILES)} Fits: {len(QUANTILES)} Quantile × 2 Zielgrößen, M1+M0) ===", flush=True)
        t0 = time.time()
        ds = build_dataset(MAIN_SCALE, k, t_rows, S)
        rs = ds["rows"][ds["sel_m"]]
        t_sel = ds["t_all"][ds["sel_m"]]
        X1 = m1_features(rs, t_sel, S, T12, C12)
        X0 = ds["m0"][ds["sel_m"]]
        ya = ds["y_amp"][ds["sel_m"]]
        yd = ds["y_dur"][ds["sel_m"]]
        years = year_of(t_sel)
        sig = ds["m0"][ds["sel_m"], 3]
        sig_fin = sig[np.isfinite(sig)]           # erste ~15 Tage ohne σ (Warmup) — ausgeschlossen
        reg_edges = np.percentile(sig_fin, [100.0 / 3, 200.0 / 3])
        regime = np.where(np.isfinite(sig), np.searchsorted(reg_edges, sig, side="right"), -1).astype(np.int8)
        sig_ok = np.isfinite(sig)
        cells = {}
        for tgt, y in (("amp", ya), ("dur", yd)):
            for q in QUANTILES:
                keep = (k == K_PRIMARY and q == Q_PRIMARY)
                c = fit_cell(X0, X1, y, q, keep_models=keep)
                if keep:
                    prim_models[f"k{k}_{tgt}"] = c.pop("models")
                pred1 = c.pop("pred1")
                c["coverage_per_year"] = {
                    str(yr): float((y[years == yr] <= pred1[years == yr]).mean()) if (years == yr).any() else None
                    for yr in range(2018, 2025)}
                c["coverage_per_regime_vol"] = {
                    ("low" if r == 0 else "mid" if r == 1 else "high"):
                        float((y[regime == r] <= pred1[regime == r]).mean()) for r in range(3)}
                c["target"] = tgt
                c["quantile"] = q
                c["k"] = k
                c["primary"] = keep
                cells[f"k{k}_{tgt}_q{int(q * 100)}"] = c
                print(f"  k{k} {tgt} q{int(q * 100)}: pinball M1={c['pinball_m1']:.5f} "
                      f"M0={c['pinball_m0']:.5f} gain={c['gain']:+.5f} cov={c['coverage_overall']:.3f} "
                      f"({c['fit_s']}s)", flush=True)
        # Outlier-Split am Primärmodell (k3, p50; Modelle WIEDERVERWENDET, keine Refits)
        outlier_split = None
        if k == K_PRIMARY and ds["outliers"]["n_outlier_legs"]:
            lid_sel = ds["leg_id"][ds["sel_m"]]
            out_mask = np.isin(lid_sel, ds["outliers"]["out_legs"])
            if out_mask.any() and (~out_mask).any():
                core = ~out_mask
                split = {}
                for tgt, y in (("amp", ya), ("dur", yd)):
                    m0p, m1p = prim_models[f"k{k}_{tgt}"]
                    p1c = pinball(y[core], m1p.predict(X1[core]), Q_PRIMARY)
                    p0c = pinball(y[core], m0p.predict(X0[core]), Q_PRIMARY)
                    split[tgt] = {"pinball_m1": p1c, "pinball_m0": p0c, "gain": p0c - p1c,
                                  "n_rows_core": int(core.sum()), "n_rows_out": int(out_mask.sum())}
                outlier_split = split
        out[f"k{k}"] = {
            "n_tps": ds["n_tps"], "n_legs": ds["n_legs"], "n_sel_rows": int(ds["n_sel"]),
            "n_oos_rows": int(ds["n_oos"]), "n_open": ds["n_open"],
            "frac": ds["frac"], "sigma_sel": ds["sigma_sel"],
            "fee_share_sel_D36": ds["fee_share_sel"], "base_rate": ds["base_rate"],
            "outliers": {kk: vv for kk, vv in ds["outliers"].items() if kk != "out_legs"},
            "outlier_split_k3_p50": outlier_split,
            "regime_edges_sigma": [round(float(e), 6) for e in reg_edges],
            "n_sigma_warmup_rows_excluded": int((~sig_ok).sum()),
            "cells": cells, "elapsed_s": round(time.time() - t0, 1),
        }
        del X1, X0
        gc.collect()
    return out, prim_models

# ------------------------------------------------------------------- Dual-Null (D-37, Primärzelle)
def run_nulls(t_rows, S, T12, C12, t1_full, prim_models, progress_cb=None):
    """D-37 Dual-Null am Primärmodell (k3 × p50, je Zielgröße):
    (1) BLOCK-NULL: Labels (amp/dur) in Blöcken ≤ 6h permutiert (Features bleiben) → Refit M0+M1.
    (2) GARCH-NULL: synthetische 12h-Preise (GARCH(1,1), Fit Selektionsmitte) → Läufe/Labels/M0/
        Kreuzungsalter/M2-Features von Grund auf neu (gleiche Codepfade) → Refit M0+M1.
    Beobachtete Gains = WIEDERVERWENDET aus dem Selektionslauf (keine Refits)."""
    print(f"\n=== DUAL-NULL (k3×p50; B_block={B_BLOCK}, B_garch={B_GARCH}) ===", flush=True)
    t0 = time.time()
    ds = build_dataset(MAIN_SCALE, K_PRIMARY, t_rows, S)
    rs = ds["rows"][ds["sel_m"]]
    t_sel = ds["t_all"][ds["sel_m"]]
    X1 = m1_features(rs, t_sel, S, T12, C12)
    X0 = ds["m0"][ds["sel_m"]]
    ya = ds["y_amp"][ds["sel_m"]]
    yd = ds["y_dur"][ds["sel_m"]]

    # Beobachtete Gains (Modelle aus dem Selektionslauf; gleicher X1/X0/y → gleiche Werte)
    gain_obs = {}
    for tgt, y in (("amp", ya), ("dur", yd)):
        m0p, m1p = prim_models[f"k{K_PRIMARY}_{tgt}"]
        p1 = pinball(y, m1p.predict(X1), Q_PRIMARY)
        p0 = pinball(y, m0p.predict(X0), Q_PRIMARY)
        gain_obs[tgt] = p0 - p1
    print(f"  beobachtet: gain_amp={gain_obs['amp']:+.5f} gain_dur={gain_obs['dur']:+.5f}", flush=True)

    # --- (1) Block-Null ---
    n = len(rs)
    starts = list(np.arange(0, n, BLOCK_ROWS))
    blocks = [np.arange(s, min(s + BLOCK_ROWS, n)) for s in starts]
    gains_block = {"amp": [], "dur": []}
    gains_garch = {"amp": [], "dur": []}   # früh initialisiert (progress_cb nutzt es schon in der Block-Schleife)
    for b in range(B_BLOCK):
        tb = time.time()
        rng = np.random.default_rng(SEED + 1000 + b)
        order = blocks.copy()
        rng.shuffle(order)
        perm = np.concatenate(order)
        g = {}
        for tgt, y in (("amp", ya), ("dur", yd)):
            m1 = make_model(Q_PRIMARY).fit(X1, y[perm])
            p1 = pinball(y[perm], m1.predict(X1), Q_PRIMARY)
            m0 = make_model(Q_PRIMARY).fit(X0, y[perm])
            p0 = pinball(y[perm], m0.predict(X0), Q_PRIMARY)
            g[tgt] = p0 - p1
            gains_block[tgt].append(g[tgt])
        print(f"  block {b + 1}/{B_BLOCK}: gain_amp={g['amp']:+.5f} gain_dur={g['dur']:+.5f} "
              f"({time.time() - tb:.0f}s)", flush=True)
        if progress_cb is not None:
            progress_cb("block", b + 1, gains_block, gains_garch, gain_obs)

    # --- (2) GARCH-Null ---
    del X1, X0   # Block-Null fertig → reale Feature-Matrizen freigeben (RAM für Synthese)
    gc.collect()
    rets12 = C12[1:] / C12[:-1] - 1.0
    i0 = int(np.searchsorted(T12, (SEL_START + SEL_END) // 2, side="left"))
    w_g, a_g, b_g = fit_garch11(rets12[max(0, i0 - GARCH_FIT_N):i0])
    n12 = len(C12)
    for b in range(B_GARCH):
        tb = time.time()
        rng = np.random.default_rng(SEED + 5000 + b)
        r = sim_garch11(n12, w_g, a_g, b_g, rng)
        p12 = C12[0] * np.exp(np.cumsum(np.log1p(np.clip(r, -0.9, None))))
        # Synthetische 1m-Serie auf dem VOLLSTÄNDIGEN 1m-Raster (gleiche Gitter wie M2-Real;
        # Stufenfunktion: jede 1m-Zeile = Close der letzten um sie ABGESCHLOSSENEN 12h-Kerze).
        pos12_full = np.clip(np.searchsorted(T12, t1_full - DT_MS["12h"], side="right") - 1, 0, n12 - 1)
        s1_full = p12[pos12_full]
        Ssyn, idx_syn = syn_s_total(t1_full, s1_full, expect_rows=len(t_rows))  # Master-Grid muss exakt reproduziert sein
        s1_master = s1_full[idx_syn]
        dsy = build_dataset_core(T12, p12, DT_MS["12h"], K_PRIMARY * sigma_sel_of("12h"), t_rows, s1_master)
        rsy = dsy["rows"][dsy["sel_m"]]
        X1y = np.empty((len(rsy), 388 + len(PAIRS_12H)), dtype=np.float32)
        X1y[:, :388] = Ssyn[rsy]
        for cix, pr in enumerate(PAIRS_12H):
            X1y[:, 388 + cix] = crossing_ages(dsy["t_all"][dsy["sel_m"]], T12, p12, pr, DT_MS["12h"]).astype(np.float32)
        X0y = dsy["m0"][dsy["sel_m"]]
        g = {}
        for tgt, y_full in (("amp", dsy["y_amp"]), ("dur", dsy["y_dur"])):
            yv = y_full[dsy["sel_m"]]
            m1 = make_model(Q_PRIMARY).fit(X1y, yv)
            p1 = pinball(yv, m1.predict(X1y), Q_PRIMARY)
            m0 = make_model(Q_PRIMARY).fit(X0y, yv)
            p0 = pinball(yv, m0.predict(X0y), Q_PRIMARY)
            g[tgt] = p0 - p1
            gains_garch[tgt].append(g[tgt])
        print(f"  garch {b + 1}/{B_GARCH}: gain_amp={g['amp']:+.5f} gain_dur={g['dur']:+.5f} "
              f"(n_rows={len(rsy)}, {time.time() - tb:.0f}s)", flush=True)
        if progress_cb is not None:
            progress_cb("garch", b + 1, gains_block, gains_garch, gain_obs)
        del Ssyn, X1y, X0y, s1_full, s1_master, p12, dsy
        gc.collect()

    def emp_p(gains, obs):
        arr = np.asarray(gains, dtype=np.float64)
        return {"p": float(np.mean(arr >= obs)),
                "n_draws": int(len(arr)),
                "p10": round(float(np.percentile(arr, 10)), 6),
                "p50": round(float(np.percentile(arr, 50)), 6),
                "p90": round(float(np.percentile(arr, 90)), 6)}

    out = {
        "primary_cell": f"k{K_PRIMARY} × q{int(Q_PRIMARY * 100)} × M1 (Claim nur hier)",
        "gain_observed": {t: round(v, 6) for t, v in gain_obs.items()},
        "block": {"n_draws": B_BLOCK, "block_ms": BLOCK_MS, "block_rows": BLOCK_ROWS,
                  "gains": {t: [round(v, 6) for v in gains_block[t]] for t in TARGETS},
                  "empirical_p": {t: emp_p(gains_block[t], gain_obs[t]) for t in TARGETS}},
        "garch": {"n_draws": B_GARCH, "params": {"w": w_g, "a": a_g, "b": b_g,
                 "fit_window": "12h-Selektions-Retours, Subsample 100k um Selektionsmitte (Seed 42+b)"},
                  "gains": {t: [round(v, 6) for v in gains_garch[t]] for t in TARGETS},
                  "empirical_p": {t: emp_p(gains_garch[t], gain_obs[t]) for t in TARGETS}},
        "note": "Spreizung p10–p90 der Null-Gains = Null-Sensitivität (F-R4-3-Muster); "
                "Budget: 1 Ziehung = 4 ML-Refits (M0+M1 × 2 Zielgrößen), Compute-gebunden",
        "elapsed_s": round(time.time() - t0, 1),
    }
    # X1/X0 wurden bereits vor der GARCH-Sektion freigegeben (RAM) — bewusst kein zweites del.
    gc.collect()
    return out

# ------------------------------------------------------------------- OOS (D-21: genau 1×, separates Grünlicht)
def run_oos(t_rows, S, T12, C12, progress_cb=None):
    """OOS-PASS (2025-01-01 → Datenende): Fit NUR auf Selektion, Bewertung NUR auf OOS-Zeilen.
    Ein Pass über alle Zellen; Claim nur Primärzelle (k3×p50). Wird NUR mit explizitem
    PHASE_D_MODE=oos + separatem Nutzer-Grünlicht aufgerufen."""
    print(f"\n=== OOS (D-21, genau 1×) — {len(K_LIST) * 2 * len(QUANTILES) * 2} Refits auf Selektion, Bewertung auf OOS ===", flush=True)
    t0 = time.time()
    out = {}
    for k in K_LIST:
        ds = build_dataset(MAIN_SCALE, k, t_rows, S)
        mo = ds["oos_m"]
        if not mo.any():
            out[f"k{k}"] = {"n_oos_rows": 0, "note": "keine OOS-Zeilen in geschlossenen Läufen"}
            if progress_cb is not None:
                progress_cb(k, out)
            continue
        rso = ds["rows"][mo]
        to = ds["t_all"][mo]
        X1o = m1_features(rso, to, S, T12, C12)
        X0o = ds["m0"][mo]
        rs = ds["rows"][ds["sel_m"]]
        X1s = m1_features(rs, ds["t_all"][ds["sel_m"]], S, T12, C12)
        X0s = ds["m0"][ds["sel_m"]]
        cells = {}
        for tgt, ys, yo in (("amp", ds["y_amp"][ds["sel_m"]], ds["y_amp"][mo]),
                            ("dur", ds["y_dur"][ds["sel_m"]], ds["y_dur"][mo])):
            for q in QUANTILES:
                m1 = make_model(q).fit(X1s, ys)
                p1o = pinball(yo, m1.predict(X1o), q)
                m0 = make_model(q).fit(X0s, ys)
                p0o = pinball(yo, m0.predict(X0o), q)
                pred1o = m1.predict(X1o)
                primary = (k == K_PRIMARY and q == Q_PRIMARY)
                cells[f"k{k}_{tgt}_q{int(q * 100)}"] = {
                    "pinball_m1": p1o, "pinball_m0": p0o, "gain": p0o - p1o,
                    "coverage_oos": float((yo <= pred1o).mean()), "primary": primary}
                print(f"  OOS k{k} {tgt} q{int(q * 100)}: pinball M1={p1o:.5f} M0={p0o:.5f} "
                      f"gain={p0o - p1o:+.5f} cov={float((yo <= pred1o).mean()):.3f}", flush=True)
        out[f"k{k}"] = {"n_oos_rows": int(mo.sum()), "n_legs_oos_share_of": ds["n_legs"],
                        "cells": cells}
        del X1o, X0o, X1s, X0s
        gc.collect()
        if progress_cb is not None:
            progress_cb(k, out)
    out["elapsed_s"] = round(time.time() - t0, 1)
    return out

# ------------------------------------------------------------------- Report
def build_meta(mode, data_files, self_tests_res, elapsed_total):
    try:
        reg = json.load(open(os.path.join(PHASE_C_OUT, "testfamily_registry.json"),
                             encoding="utf-8"))
        reg_status = reg.get("status", "n/a")
    except Exception:
        reg_status = "Registry nicht lesbar"
    return {
        "tool": "phase_d_modeling.py (WP-014 §2 Phase-D-Vorregistrierung; kanonisch F-R4-2 = kaskade_a0a.zigzag)",
        "date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
        "mode": mode,
        "spec": ["WP-014 §2 (Vorregistrierung) + §4 (Entscheidungen 2026-11-17)",
                 "WH-001 v1.11 §4.6 (Lauf-Achse, primäre M4-Achse)",
                 "LTM #48 (C/D-Grünlicht, 6 Bedingungen)"],
        "decisions_user_2026_11_17": {
            "4.1_quantiles": "/".join(f"p{int(q * 100)}" for q in QUANTILES) + f" (p{int(Q_PRIMARY * 100)} primär)",
            "4.2_models": "M1 = Histogram-Gradienten-Quantil (einziges gezähltes Modell); M0 = M1-Familie/4 Preis-Features (Grundlinie, nicht gezählt)",
            "4.3_count_rule": f"Restweg + Restdauer gezählt → {len(K_LIST)} × 2 × {len(QUANTILES)} × 1 = {len(K_LIST) * 2 * len(QUANTILES)} Zellen (12h)",
            "4.4_green_light": "Selektionslauf (OOS = separates Grünlicht, D-21)",
        },
        "registry_status": reg_status,
        "selection_window": {"start_utc": fmt_utc(SEL_START), "end_utc_excl": fmt_utc(SEL_END),
                             "oos": "2025-01-01 → Datenende, unangetastet (D-21), OOS-Pass = separates Grünlicht"},
        "null_mechanics_fixed": {
            "block": f"Labels in Blöcken ≤ {BLOCK_MS // 3_600_000} h ({BLOCK_ROWS} Master-Zeilen) permutiert, Features bleiben, M0+M1 neu",
            "garch": "GARCH(1,1) auf 12h-Selektions-Retours; Läufe/Labels/M0/Kreuzungsalter/M2-Features von Grund auf neu (gleiche Codepfade)",
            "draws": f"B_block = {B_BLOCK}, B_garch = {B_GARCH} (Budget: 1 Ziehung = 4 ML-Refits ≈ 12 min)",
            "empirical_p": "Anteil Null-Ziehungen mit Gain ≥ beobachtetem Gain (Primärzelle k3×p50, je Zielgröße)",
        },
        "primary_cell": "k3 × p50 × {Restweg, Restdauer} × M1 (Claim nur hier, VOR OOS fixiert)",
        "data_files": data_files,
        "self_tests": self_tests_res,
        "determinism": "OK (Seed 42, OMP=1, kein RNG im Datenpfad; t12 = Doppel-Lauf bit-identisch)"
                        if self_tests_res["all_ok"] else "FAIL — s. Self-Tests",
        "elapsed_total_s": round(elapsed_total, 1),
    }

def write_report(report, rep_path, summary_path):
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    meta = report["meta"]
    L = []
    A = L.append
    A("# Phase D — Verteilungsvorhersage vs. Preis-Grundlinie: Zusammenfassung (WP-014 §2)")
    A("")
    oos_note = ("OOS-PASS AUSGEFÜHRT (D-21, genau 1×) — Bewertung NUR auf OOS-Zeilen (2025-01-01 → Datenende)"
                if meta.get("mode") == "oos" else "OOS unangetastet (D-21)")
    A(f"> Erzeugt: {meta['date_utc']} UTC · Modus `{meta['mode']}` · "
      f"Selektion {meta['selection_window']['start_utc']} → {meta['selection_window']['end_utc_excl']} (exkl.) · "
      f"{oos_note}")
    A(">")
    q_text = "/".join("p" + str(int(q * 100)) for q in QUANTILES)
    n_cells_txt = str(len(K_LIST) * 2 * len(QUANTILES))
    A(f"> **Entscheidungen (Nutzer, WP-014 §4 / WP-015 E.3):** "
      f"(a) {q_text} (p{int(Q_PRIMARY * 100)} primär) · "
      "(a) M1 = Histogram-Gradienten-Quantil (einzig gezählt; M0 = Grundlinie, nicht gezählt) · "
      f"(a) Restweg + Restdauer gezählt → **{n_cells_txt} Zellen** · (a) Grünlicht Selektionslauf.")
    A("")
    if "dev" in report:
        d = report["dev"]
        A("## DEV 1h (nicht gezählt, kein Claim — Pipeline-Debug)")
        A("")
        A("| Zielgröße | Pinball M1 | Pinball M0 | Gain | Abdeckung | n Zeilen (Selektion) |")
        A("|---|---|---|---|---|---|")
        for key, c in d["cells"].items():
            tgt = key.split("_")[0]
            A(f"| {tgt} | {c['pinball_m1']:.5f} | {c['pinball_m0']:.5f} | {c['gain']:+.5f} | "
              f"{c['coverage_overall']:.3f} | {d['n_sel_rows']:,} |")
        A("")
    if "selection" in report:
        sel = report["selection"]
        A(f"## SELECTION 12h ({len(K_LIST) * 2 * len(QUANTILES)} gezählte Zellen "
          f"(je mit M0-Grundlinie); OOS AUSGESCHLOSSEN)")
        A("")
        A("| Zelle (k, Zielgröße, Quantile) | Pinball M1 | Pinball M0 | **Gain** | Abdeckung | primär |")
        A("|---|---|---|---|---|---|")
        for k in K_LIST:
            blk = sel[f"k{k}"]
            for key, c in blk["cells"].items():
                A(f"| k{k} {c['target']} q{int(c['quantile'] * 100)} "
                  f"| {c['pinball_m1']:.5f} | {c['pinball_m0']:.5f} | **{c['gain']:+.5f}** | "
                  f"{c['coverage_overall']:.3f} | {'**JA**' if c['primary'] else '—'} |")
        A("")
        A("**Label-Statistik (Selektion):**")
        A("")
        A("| k | n TP | n Läufe | n Zeilen | Gebühr 0,4 % (Restweg >) | Anteil Up-Zeilen | Outlier-Läufe |")
        A("|---|---|---|---|---|---|---|")
        for k in K_LIST:
            blk = sel[f"k{k}"]
            br = blk["base_rate"]
            A(f"| {k} | {blk['n_tps']} | {blk['n_legs']} | {blk['n_sel_rows']:,} | "
              f"{(blk['fee_share_sel_D36'] or 0) * 100:.1f} % | {(br['share_up_rows'] or 0) * 100:.1f} % | "
              f"{blk['outliers']['n_outlier_legs']} |")
        A("")
    if "nulls" in report:
        nl = report["nulls"]
        A("## DUAL-NULL (Primärzelle k3×p50 — D-37)")
        A("")
        A("| Null | Zielgröße | Null p10 | Null p50 | Null p90 | **empirisches p** | Ziehungen |")
        A("|---|---|---|---|---|---|---|")
        for name in ("block", "garch"):
            for t in TARGETS:
                e = nl[name]["empirical_p"][t]
                A(f"| {name} | {t} | {e['p10']:+.5f} | {e['p50']:+.5f} | {e['p90']:+.5f} | "
                  f"**{e['p']:.3f}** | {e['n_draws']} |")
        A("")
        A(f"Beobachtete Gains: amp **{nl['gain_observed']['amp']:+.5f}** · "
          f"dur **{nl['gain_observed']['dur']:+.5f}** — "
          f"Gain > 0 = Multi-TF-Zustand trägt in-sample über die Preis-Grundlinie hinaus; "
          "empirisches p = Chance-Niveau (Dual-Null).")
        A("")
    if "oos" in report:
        oos = report["oos"]
        A("## OOS-PASS (D-21, genau 1×) — Fit NUR auf Selektion, Bewertung NUR auf OOS-Zeilen (2025-01-01 → Datenende)")
        A("")
        for k in K_LIST:
            blk = oos.get(f"k{k}") or {}
            cells = blk.get("cells")
            if not cells:
                A(f"**k{k}:** {blk.get('note', 'keine OOS-Zeilen')}")
                A("")
                continue
            A(f"### k{k} (OOS-Zeilen: {blk.get('n_oos_rows', 0):,} · geschlossene Läufe gesamt: {blk.get('n_legs_oos_share_of', 'n/a')})")
            A("")
            A("| Zielgröße | Quantile | Pinball M1 (OOS) | Pinball M0 (OOS) | **Gain (OOS)** | Abdeckung (OOS) | primär |")
            A("|---|---|---|---|---|---|---|")
            for key, c in cells.items():
                tgt = key.split("_")[1]
                q = key.split("_")[-1].replace("q", "p")
                A(f"| {tgt} | {q} | {c['pinball_m1']:.5f} | {c['pinball_m0']:.5f} | **{c['gain']:+.5f}** | "
                  f"{c['coverage_oos']:.3f} | {'**JA**' if c['primary'] else '—'} |")
            A("")
    stt = meta["self_tests"]
    A(f"Self-Tests: {stt['n_ok']}/{stt['n_total']} · Determinismus: {meta['determinism']} · "
      f"Laufzeit gesamt: {meta['elapsed_total_s']} s")
    A("")
    A("### Daten (SHA-256)")
    A("")
    A("| Datei | SHA-256 |")
    A("|---|---|")
    for p2, d2 in meta["data_files"].items():
        A(f"| `{p2}` | `{d2}` |")
    A("")
    A("### Reproduktion")
    A("")
    A("```bash")
    A("cd Tiefpassfilter-verschiedener-Ordnung")
    A("WORKING/TOOLS/.venv/bin/python WORKING/TOOLS/phase_d/phase_d_modeling.py            # full (dev+selection+nulls)")
    A("PHASE_D_MODE=dev|selection|nulls|oos WORKING/TOOLS/.venv/bin/python WORKING/TOOLS/phase_d/phase_d_modeling.py")
    A("```")
    A("")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("\n".join(L))

# ------------------------------------------------------------------- Live-Checkpoint (GL-001: immer sauber zwischenspeichern)
LIVE_PATH = os.path.join(OUT, "phase_d_report_live.json")
def flush_live(report, note):
    """Live-Checkpoint (GL-001, Nutzer-Instruktion 4.5): jede abgeschlossene Stufe/Ziehung
    landet SOFORT maschinenlesbar auf Platte — ein Crash am Ende kostet keine Ziehung mehr.
    Kanonischer End-Report = phase_d_report.json + phase_d_summary.md (nur am Ende geschrieben).
    Rein I/O: keine Datenmutation, kein RNG → keine Wirkung auf die numerischen Ergebnisse."""
    with open(LIVE_PATH, "w", encoding="utf-8") as f:
        json.dump({**report,
                   "live_checkpoint": {"note": note,
                                       "ts_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")}},
                  f, ensure_ascii=False, indent=1)
    print(f"  [LIVE-CHECKPOINT] {note} → {os.path.basename(LIVE_PATH)}", flush=True)

def oos_progress_cb(report):
    """Callback für run_oos: schreibt nach JEDEM k-Block den aktuellen OOS-Stand (GL-001).
    D-21: OOS = genau 1× — ein Crash in der Mitte darf keinen Block kosten."""
    def _cb(k, out):
        r = dict(report)
        r["oos"] = {kk: vv for kk, vv in out.items() if kk != "elapsed_s"}
        r["oos"]["status"] = f"LIVE-CHECKPOINT (GL-001) — k{k} fertig; kanonisch = phase_d_oos_report.json"
        flush_live(r, f"OOS: k{k} fertig")
    return _cb

def null_progress_cb(report):
    """Callback für run_nulls: schreibt nach JEDEM Draw den aktuellen Null-Stand (GL-001)."""
    def _cb(stage, done, gains_block, gains_garch, gain_obs):
        r = dict(report)
        r["nulls"] = {
            "primary_cell": "k3 × p50 × {Restweg, Restdauer} × M1 (Claim nur hier)",
            "gain_observed": {t: round(v, 6) for t, v in gain_obs.items()},
            "block": {"done": done if stage == "block" else len(gains_block[TARGETS[0]]), "total": B_BLOCK,
                      "gains": {t: [round(v, 6) for v in gains_block[t]] for t in TARGETS}},
            "garch": {"done": done if stage == "garch" else len(gains_garch[TARGETS[0]]), "total": B_GARCH,
                      "gains": {t: [round(v, 6) for v in gains_garch[t]] for t in TARGETS}},
            "status": "LIVE-CHECKPOINT (GL-001) — kanonisch = phase_d_report.json",
        }
        flush_live(r, f"Dual-Null: {stage} {done} gezogen")
    return _cb

# ------------------------------------------------------------------- Main
def main():
    global LIVE_PATH   # OOS-Modus nutzt ein eigenes Live-Checkpoint-File (flush_live liest das Global)
    t_start = time.time()
    print("=== Phase D — Verteilungsvorhersage vs. Preis-Grundlinie (WP-014) ===", flush=True)
    print(f"Modus: {MODE} · B_block={B_BLOCK} · B_garch={B_GARCH} · OMP=1 · Seed {SEED}", flush=True)
    os.makedirs(OUT, exist_ok=True)

    # OOS-Modus (D-21, genau 1×): EIGENE Artefakte — der kanonische In-Sample-Report
    # (phase_d_report.json/phase_d_summary.md) bleibt dadurch unangetastet.
    if MODE == "oos":
        rp = os.path.join(OUT, "phase_d_oos_report.json")
        sp = os.path.join(OUT, "phase_d_oos_summary.md")
        LIVE_PATH = os.path.join(OUT, "phase_d_oos_live.json")
    else:
        rp = os.path.join(OUT, "phase_d_report.json")
        sp = os.path.join(OUT, "phase_d_summary.md")

    # Daten (read-only; P-1: S_total unverändert)
    S = np.lib.format.open_memmap(os.path.join(M2, "S_total.npy"), mode="r")
    t_rows = np.load(os.path.join(M2, "times.npy")).astype(np.int64)
    T12, C12 = load_scale("12h")
    t1_full = np.load(os.path.join(DATA, f"{SYMBOL}_1m.npy"))[:, 0].astype(np.int64)
    def rel(p):
        return os.path.relpath(p, TPF_ROOT)
    data_files = {
        rel(os.path.join(M2, "S_total.npy")): sha256_file(os.path.join(M2, "S_total.npy")),
        rel(os.path.join(M2, "times.npy")): sha256_file(os.path.join(M2, "times.npy")),
        f"data/{SYMBOL}_12h.npy": sha256_file(os.path.join(DATA, f"{SYMBOL}_12h.npy")),
        f"data/{SYMBOL}_1h.npy": sha256_file(os.path.join(DATA, f"{SYMBOL}_1h.npy")),
        f"data/{SYMBOL}_1m.npy (GARCH-Null)": sha256_file(os.path.join(DATA, f"{SYMBOL}_1m.npy")),
    }

    report = {}
    st_res = self_tests(t_rows, S)
    if not st_res["all_ok"]:
        report = {"meta": build_meta(MODE, data_files, st_res, time.time() - t_start),
                  "error": "Self-Tests nicht alle grün — kein Lauf ausgeführt (Report nur deskriptiv)."}
        write_report(report, rp, sp)
        print(f"ABBRUCH: Self-Tests {st_res['n_ok']}/{st_res['n_total']} — s. {rp}", flush=True)
        return 1

    run_dev_mode = MODE in ("full", "dev", "quick")
    run_sel_mode = MODE in ("full", "selection", "nulls", "quick")
    run_null_mode = MODE in ("full", "nulls", "quick")

    prim_models = None
    if run_dev_mode:
        report["dev"] = run_dev(t_rows, S, T12, C12)
        flush_live(report, "DEV fertig")
    if run_sel_mode:
        report["selection"], prim_models = run_selection(t_rows, S, T12, C12)
        flush_live(report, f"Selection fertig ({len(K_LIST) * 2 * len(QUANTILES)} gezählte Zellen)")
    if run_null_mode:
        report["nulls"] = run_nulls(t_rows, S, T12, C12, t1_full, prim_models,
                                    progress_cb=null_progress_cb(report))
    if MODE == "oos":
        print("\n⚠ OOS-MODUS: D-21 — genau 1×, SEPARATES NUTZER-GRÜNLICHT VORAUSSETZT (WP-014 §2.9)", flush=True)
        report["oos"] = run_oos(t_rows, S, T12, C12, progress_cb=oos_progress_cb(report))
        flush_live(report, "OOS fertig")

    report["meta"] = build_meta(MODE, data_files, st_res, time.time() - t_start)
    if MODE == "selftests":
        # F8-Fix (2026-11-23): Selftest-Modus darf NIE schreiben — er überschrieb am 22.11.
        # den kanonischen phase_d_report.json (P-1-Verstoß; via Freeze-SHA-Abgleich entdeckt).
        print("SELFTESTS-Modus: KEIN Report-Schreiben (P-1-Schutz, F8) — kanonische Artefakte unangetastet.", flush=True)
        return 0
    write_report(report, rp, sp)

    # Konsolen-Fazit
    print("\n=== FAZIT ===", flush=True)
    if "selection" in report:
        for k in K_LIST:
            blk = report["selection"][f"k{k}"]
            for tgt in TARGETS:
                c = blk["cells"][f"k{k}_{tgt}_q50"]
                print(f"  k{k} {tgt} p50: Gain = {c['gain']:+.5f} (Pinball M0 {c['pinball_m0']:.5f} − "
                      f"M1 {c['pinball_m1']:.5f}){'  [PRIMÄRZELLE]' if c['primary'] else ''}", flush=True)
    if "nulls" in report:
        for name in ("block", "garch"):
            for t in TARGETS:
                e = report["nulls"][name]["empirical_p"][t]
                print(f"  Null {name} {t}: empirisches p = {e['p']:.3f} "
                      f"(Null p50 {e['p50']:+.5f}; beobachtet {report['nulls']['gain_observed'][t]:+.5f})",
                      flush=True)
    if "oos" in report:
        for k in K_LIST:
            blk = report["oos"].get(f"k{k}") or {}
            cells = blk.get("cells") or {}
            for tgt in TARGETS:
                c = cells.get(f"k{k}_{tgt}_q50")
                if c is not None:
                    print(f"  OOS k{k} {tgt} p50: Gain = {c['gain']:+.5f} (Pinball M0 {c['pinball_m0']:.5f} − "
                          f"M1 {c['pinball_m1']:.5f}){'  [PRIMÄRZELLE]' if c['primary'] else ''}", flush=True)
    print(f"Self-Tests: {st_res['n_ok']}/{st_res['n_total']} · Laufzeit: {time.time() - t_start:.0f} s", flush=True)
    print(f"Report: {os.path.relpath(rp, TPF_ROOT)} · Summary: {os.path.relpath(sp, TPF_ROOT)}", flush=True)
    if MODE == "oos":
        print("OOS-PASS AUSGEFÜHRT (D-21: genau 1× — danach KEINE weiteren OOS-Läufe; Claim nur Primärzelle).", flush=True)
    else:
        print("OOS (D-21) bleibt ANGETASTET — OOS-Pass = separates Grünlicht (Modus oos).", flush=True)
    return 0

if __name__ == "__main__":
    sys.exit(main())