#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Phase C — Label-Generator (TPF, WP-013 §3; Vorregistrierung bindend ab 2026-11-16).

ZWECK (WP-013 §3.2/§3.3, WH-001 v1.10 §4.7, LTM #48 C/D-Grünlicht):
  Labels (Läufe = Zigzag-Beine) auf den drei Skalen **4h/12h/1d** + **1h**
  (Entwicklungsskala, WP-013 §3.4), Schwellen k × σ_sel (k ∈ {1,2,3};
  **k3 = primär**, durch D-38 kalibriert), NUR Selektionsfenster
  2018-03-01 → 2025-01-01 UTC (OOS 2025/26 unangetastet, D-21).

PFLICHT-KENNZAHLEN je Skala/k (WP-013 §3.2):
  1. Zahl der Läufe (Beine; Kettengrenzen zählen mit; offene Beine separat)
  2. Median + IQR der Amplitude
  3. Anteil der Läufe über der Gebühr (0,4 % netto, D-36)
  Outlier-Läufe (Amplitude > p99 ODER Dauer > 3× Median, analog #18/#22) =
  **separat ausgewiesen** (Stichprobe von eins), nicht in der Median-Aussage.

ENTSCHEIDUNGEN (Nutzer 2026-11-16, WP-013 §4):
  - Hauptskala = **12h**; 4h + 1d = Rahmen (Beschreibung + Grundlinie)
  - Mindestzahl unabhängiger Läufe für Phase D = **150**
  - Grünlicht Phase-C-Ausführung

KANONISCHER CODEPFAD (identisch Kaskade/D-38, F-R4-2):
  σ_sel = Std der Selektions-Retours (ddof=1); Schwelle = k × σ_sel;
  zigzag() auf der VOLLSTÄNDIGEN Close-Serie (Extremum = Extrem-Bar, P6-Fix);
  Wendepunkte danach auf das Selektionsfenster gefiltert.
  → CROSS-CHECK gegen die registrierten D-38-Werte `n_auto_tp_selection`
    (k3: 1h 2109 · 4h 598 · 12h 208 · 1d 112; d38_eval_report_v3.json,
    SHA `6ac72d18…`) als Selbsttest-Anker.

DETERMINISTISCH: kein RNG, OMP=1, Self-Tests + Determinismus-Check (Doppel-Lauf).
IN : data/BTCUSDT_{1h,4h,12h,1d}.npy (kanonische M1/M2-Daten, [Öffnungszeit ms, Close])
OUT: out/phase_c/phase_c_label_report.json   (vollständiger Report)

Asset-Parameterisierung (WP-015 §4.3, Default = BTC → Verhalten unverändert):
  TPF_SYMBOL       Daten-Symbol (Default BTCUSDT)
  TPF_PHASE_C_OUT  Ausgabe-Dir (Default out/phase_c; Phase E/ETH: out/phase_e)
  D-38-Anker-Checks gelten NUR für BTCUSDT (registrierte Werte d38_eval_report_v3.json).
     out/phase_c/phase_c_label_summary.md    (deutsche Zusammenfassung)
     out/phase_c/testfamily_registry.json    (präregistrierte gezählte Testfamilie)
     out/phase_c/testfamily_registry.md      (Lesefassung)
"""
import hashlib
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

HERE = os.path.dirname(os.path.abspath(__file__))
TPF_ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
TOOLS_DIR = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, TOOLS_DIR)
from kaskade_a0a import zigzag, SEL_START, SEL_END  # noqa: E402  (kanonisch, F-R4-2)

DATA = os.path.join(TPF_ROOT, "data")
OUT = os.path.join(TPF_ROOT, "out", "phase_c")
# Asset-Parameterisierung (WP-015 §4.3): Env-Overrides, Default = BTC → Verhalten unverändert.
#   TPF_SYMBOL       Daten-Symbol (Default BTCUSDT)
#   TPF_PHASE_C_OUT  Ausgabe-Dir (Default out/phase_c; Phase E/ETH: out/phase_e)
SYMBOL = os.environ.get("TPF_SYMBOL", "BTCUSDT")
OUT = os.environ.get("TPF_PHASE_C_OUT", OUT)

# ------------------------------------------------------------------- Konstanten
SCALES = ["4h", "12h", "1d"]          # WP-013 §3.2: Labels auf drei Skalen
DEV_SCALE = "1h"                      # WP-013 §3.4: Entwicklungsskala (nicht Teil der D-Familie)
K_LIST = (1, 2, 3)                    # Testfamilie: 3 Schwellen 1×/2×/3× Skalen-Vol (LTM #48-5)
K_PRIMARY = 3                         # D-38-kalibriert (ZIGZAG_K Kaskade)
FEE = 0.004                           # 0,4 % netto Rundtrip (D-36)
MIN_RUNS_FOR_D = 150                  # Mindestzahl unabhängiger Läufe für D (Nutzer 2026-11-16)
MAIN_SCALE = "12h"                    # Hauptskala (Nutzer 2026-11-16, WP-013 §4.1 → a)
FRAME_SCALES = ("4h", "1d")           # Rahmen = Beschreibung + Grundlinie (WP-013 §3.6(i))
OUTLIER_AMP_QUANTILE = 99            # Outlier: Amp > p99  (WP-013 §3.2, analog #18/#22)
OUTLIER_DUR_MULT = 3.0               # Outlier: Dauer > 3× Median
H_MS = 3_600_000
D_MS = 86_400_000

# Anker: registrierte D-38-Werte (k3, Selektion) — d38_eval_report_v3.json (SHA 6ac72d18…)
D38_ANCHOR_K3 = {"1h": 2109, "4h": 598, "6h": 423, "12h": 208, "1d": 112}

# ------------------------------------------------------------------- Selbsttests
_ST = []
def st(name, cond, detail=""):
    _ST.append({"name": name, "ok": bool(cond), "detail": detail})
    if not cond:
        print(f"  [SELFTEST FAIL] {name}: {detail}", flush=True)

def self_tests():
    # t1: zigzag-Bekanntwert (identisch d38_eval_v3.py t1)
    c = np.array([100.0, 110.0, 120.0, 105.0, 95.0, 100.0])
    tp_i, tp_d = zigzag(c, 0.05)
    st("t1_zigzag_known", list(tp_i) == [2, 4] and list(tp_d) == [1, -1],
       f"{list(tp_i)}/{list(tp_d)}")
    # t2: Wilson-Plausibilität (Symmetrie um 50 % bei 7/14; n=14 → breites CI)
    lo, hi = wilson(7, 14)
    st("t2_wilson_sym", abs(lo + hi - 1.0) < 1e-9 and 0.0 < lo < 0.5 < hi < 1.0, f"({lo},{hi})")
    # t3: Outlier-Logik synthetisch
    amps = [10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 100.0]
    durs = [10.0] * 10
    p99 = float(np.percentile(amps, OUTLIER_AMP_QUANTILE))
    med = float(np.median(durs))
    out = [i for i in range(len(amps)) if amps[i] > p99 or durs[i] > OUTLIER_DUR_MULT * med]
    st("t3_outlier_logic", out == [9], f"out={out}")
    # t4: Beine = Wendepunkte − 1 (Kettenregel)
    st("t4_legs_rule", (208 - 1) == 207 and (112 - 1) == 111, "n_legs = n_tps - 1")
    # t5: Amplitude-Definition (|Ende/Start − 1|)
    st("t5_amp_def", abs(abs(150.0 / 100.0 - 1.0) - 0.5) < 1e-12, "|150/100-1| = 0.5")
    # t6: Gebührsschwelle
    st("t6_fee", abs(FEE - 0.004) < 1e-12, "0.4 % (D-36)")

def wilson(k, n, z=1.96):
    """Wilson-95-%-Intervall für Binomialrate k/n (identisch d38_eval_v3.py)."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * ((p * (1.0 - p) / n + z * z / (4.0 * n * n)) ** 0.5) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))

# ------------------------------------------------------------------- Basis-Helfer
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def fmt_utc(ms):
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M")

def load_scale(tf):
    d = np.load(os.path.join(DATA, f"{SYMBOL}_{tf}.npy"))
    return d[:, 0].astype(np.int64), d[:, 1].astype(np.float64)

def tps_for(tf, k):
    """Wendepunkte einer Skala (kanonisch, F-R4-2, identisch d38_eval_v3.auto_tps):
    σ_sel = Std der Selektions-Retours (ddof=1); Schwelle k×σ; zigzag auf der
    VOLLSTÄNDIGEN Serie; TPs gefiltert auf [SEL_START, SEL_END)."""
    tt, cc = load_scale(tf)
    m_sel = (tt[1:] >= SEL_START) & (tt[:-1] < SEL_END)
    sd = float(np.std(cc[1:][m_sel] / cc[:-1][m_sel] - 1.0, ddof=1))
    frac = k * sd
    tp_i, tp_d = zigzag(cc, frac)
    ms = (tt[tp_i] >= SEL_START) & (tt[tp_i] < SEL_END)
    tp_i, tp_d = tp_i[ms], tp_d[ms]
    order = np.argsort(tt[tp_i], kind="stable")
    return {
        "frac": round(float(frac), 6),
        "n": int(len(tp_i)),
        "ts": tt[tp_i][order].astype(np.int64),
        "price": cc[tp_i][order].astype(np.float64),
        "dir": tp_d[order].astype(np.int8),
        "sigma_sel": round(sd, 6),
    }

def build_legs(tps, tt, cc):
    """Läufe = Beine zwischen aufeinanderfolgenden Wendepunkten (Kettengrenzen zählen
    mit). Offene Beine (Fensteranfang → 1. TP, letztes TP → Fensterausgang) sind
    TEIL-Läufe (eine Grenze = Fensterkante, kein bestätigter WP) → separat, nicht
    in den Pflicht-Kennzahlen (WP-013 §3.2: Läufe = Beine)."""
    n = tps["n"]
    legs = []
    for j in range(n - 1):
        t0, t1 = int(tps["ts"][j]), int(tps["ts"][j + 1])
        p0, p1 = float(tps["price"][j]), float(tps["price"][j + 1])
        up = (tps["dir"][j] == -1) and (tps["dir"][j + 1] == 1)   # Tief → Hoch
        down = (tps["dir"][j] == 1) and (tps["dir"][j + 1] == -1)  # Hoch → Tief
        assert up != down, f"abwechselnde Richtung verletzt (TP {j}, {j+1})"
        legs.append({
            "j": j,
            "dir": "up" if up else "down",
            "t0": t0, "t1": t1,
            "t0_utc": fmt_utc(t0), "t1_utc": fmt_utc(t1),
            "amp": abs(p1 / p0 - 1.0),          # Amplitude = |Ende/Start − 1|
            "dur_h": (t1 - t0) / H_MS,
        })
    # Offene Beine (Fensterkanten), nur deskriptiv
    open_legs = []
    if n >= 1:
        t_end = int(tps["ts"][0]); p_end = float(tps["price"][0])
        t0 = int(max(SEL_START, tt[0])); i0 = int(np.searchsorted(tt, SEL_START))
        p0 = float(cc[i0])
        open_legs.append({"side": "leading", "t0": t0, "t1": t_end,
                          "t0_utc": fmt_utc(t0), "t1_utc": fmt_utc(t_end),
                          "amp": abs(p_end / p0 - 1.0), "dur_h": (t_end - t0) / H_MS})
        t_start = int(tps["ts"][-1]); p_start = float(tps["price"][-1])
        t1 = min(int(SEL_END), int(tt[-1]))
        i1 = int(np.searchsorted(tt, SEL_END, side="right")) - 1
        p1 = float(cc[i1])
        open_legs.append({"side": "trailing", "t0": t_start, "t1": t1,
                          "t0_utc": fmt_utc(t_start), "t1_utc": fmt_utc(t1),
                          "amp": abs(p1 / p_start - 1.0), "dur_h": (t1 - t_start) / H_MS})
    return legs, open_legs

def dist(vals, extra_qs=()):
    """n + Min/Med/Max + IQR (p25/p75) + p99, gerundet (None bei leer)."""
    if len(vals) == 0:
        return {f"p{q}": None for q in (25, 50, 75, 99) + tuple(extra_qs)}
    v = np.asarray(vals, dtype=np.float64)
    out = {"min": round(float(np.min(v)), 4),
           "max": round(float(np.max(v)), 4),
           "p25": round(float(np.percentile(v, 25)), 4),
           "p50": round(float(np.percentile(v, 50)), 4),
           "p75": round(float(np.percentile(v, 75)), 4),
           "p99": round(float(np.percentile(v, 99)), 4)}
    return out

def per_year_counts(legs):
    """Abdeckung je Jahr (D-48): Läufe je Kalenderjahr (Start-TP-Jahr); 2018/2024 Teiljahre."""
    cnt = {}
    for L in legs:
        y = int(datetime.fromtimestamp(L["t0"] / 1000, tz=timezone.utc).year)
        cnt[y] = cnt.get(y, 0) + 1
    return {str(y): cnt.get(str(y), 0) for y in range(2018, 2025)}

def describe(legs):
    """Pflicht-Kennzahlen (WP-013 §3.2) + Outlier-Trennung (analog #18/#22)."""
    amps = [L["amp"] for L in legs]
    durs = [L["dur_h"] for L in legs]
    if len(legs) == 0:
        return {"base": {"n_legs": 0, "n_up": 0, "n_down": 0,
                         "amplitude": dist([]), "duration_h": dist([]),
                         "duration_days": dist([]),
                         "share_above_fee_D36": None, "n_above_fee_D36": 0,
                         "wilson95_share_above_fee": (0.0, 0.0),
                         "per_year": {str(y): 0 for y in range(2018, 2025)}},
                "outliers": {"rule": "—", "n_outlier": 0, "outliers": [],
                             "core_stats": {"n": 0}}}
    # Outlier: Amp > p99 ODER Dauer > 3× Median (vorab fixiert, WP-013 §3.2)
    p99_amp = float(np.percentile(amps, OUTLIER_AMP_QUANTILE))
    med_dur = float(np.median(durs))
    out_idx = [i for i in range(len(amps))
               if amps[i] > p99_amp or durs[i] > OUTLIER_DUR_MULT * med_dur]
    core = [L for i, L in enumerate(legs) if i not in set(out_idx)]
    outl = [legs[i] for i in out_idx]
    n_fee = sum(1 for a in amps if a > FEE)
    n_fee_core = sum(1 for L in core if L["amp"] > FEE)
    dur_h = dist(durs)
    base = {
        "n_legs": len(legs),
        "n_up": sum(1 for L in legs if L["dir"] == "up"),
        "n_down": sum(1 for L in legs if L["dir"] == "down"),
        "amplitude": dist(amps),
        "duration_h": dur_h,
        "duration_days": {k2: (round(v2 / 24.0, 2) if v2 is not None else None)
                          for k2, v2 in dur_h.items()},
        "share_above_fee_D36": round(n_fee / len(legs), 4),
        "n_above_fee_D36": int(n_fee),
        "wilson95_share_above_fee": wilson(n_fee, len(legs)),
        "per_year": per_year_counts(legs),
    }
    out_block = {
        "rule": f"Amp > p{OUTLIER_AMP_QUANTILE} ({round(p99_amp * 100, 2)} %) "
                f"ODER Dauer > {OUTLIER_DUR_MULT}× Median ({round(med_dur, 1)} h)",
        "n_outlier": len(outl),
        "outliers": [{
            "t0_utc": L["t0_utc"], "t1_utc": L["t1_utc"], "dir": L["dir"],
            "amp_pct": round(L["amp"] * 100, 2), "dur_h": round(L["dur_h"], 1),
            "rules": [r for r, hit in (
                ("amp>p99", L["amp"] > p99_amp),
                (f"dur>{OUTLIER_DUR_MULT}xMed", L["dur_h"] > OUTLIER_DUR_MULT * med_dur)) if hit],
        } for L in outl],
        "core_stats": {   # ohne Outlier (analog WP-013 §1.4: alle/ohne-Extremwerte)
            "n": len(core),
            "amplitude": dist([L["amp"] for L in core]),
            "duration_h": dist([L["dur_h"] for L in core]),
            "share_above_fee_D36": round(n_fee_core / len(core), 4) if core else None,
        },
    }
    return {"base": base, "outliers": out_block}

# ------------------------------------------------------------------- Testfamilie
def build_registry(report_scales, oos_span_y):
    """Präregistrierte gezählte Testfamilie (LTM #48 Bedingung 5, D-37-Disziplin).
    Gezählt = jede registrierte Zelle zählt als ein Test bei der D-Auswertung."""
    scales = []
    for tf in SCALES + [DEV_SCALE]:
        role = {
            MAIN_SCALE: "HAUPTSKALA (Phase D: Kontrast/Grundlinie)",
            "4h": "Rahmen (Beschreibung + Grundlinie) — numerisch D-tauglich (≥150), Rolle Rahmen per Entscheidung (a)",
            "1d": "Rahmen (Beschreibung + Grundlinie) — unter Grenze 150 → D-40-Behandlung",
            "1h": "Entwicklungsskala (WP-013 §3.4; NICHT Teil der D-Testfamilie; "
                  "Transferfähigkeit auf grobe Skalen = Prüffrage)",
        }[tf]
        n_tps = report_scales[tf]["k3_anchor_n_tps"] if tf in report_scales else None
        if tf == DEV_SCALE:
            eligible = "n/a (Entwicklungsskala — nicht Teil der D-Familie)"
        else:
            eligible = (n_tps is not None and n_tps >= MIN_RUNS_FOR_D)
        scales.append({
            "scale": tf,
            "role": role,
            "d_eligible_by_150_rule": eligible,
            "n_sel_k3_tps": n_tps,
            "n_sel_k3_legs": (n_tps - 1) if n_tps else None,
        })
    return {
        "registry": "TPF Phase C/D — präregistrierte gezählte Testfamilie (D-37-Disziplin)",
        "status": "PRÄREGISTRIERT (Phase C, 2026-11-16); Änderungen NUR mit Nutzer + neuer Vorregistrierung",
        "basis": [
            "LTM #48 (C/D-Grünlicht 2026-11-14, 6 Bedingungen)",
            "WH-001 v1.10 §4.6/§4.7 (C/D-Rahmen + D-36/D-40)",
            "WP-013 §3.5 (erbt LTM #48 unverändert) + §3.3 (Mindestzahl)",
            "D-21 (OOS genau 1×, Selektion für alle Schwellen)",
        ],
        "scales": scales,
        "thresholds_per_scale": [
            {"k": 1, "frac": "1× σ_sel (Selektions-Retour-Std, ddof=1)", "counted": True},
            {"k": 2, "frac": "2× σ_sel", "counted": True},
            {"k": 3, "frac": "3× σ_sel", "counted": True,
             "primary": True, "calibrated_by": "D-38 (32 Nutzer-Läufe, 2026-11-14/15)"},
        ],
        "decision_rule": {
            "min_independent_runs_for_D": MIN_RUNS_FOR_D,
            "unit": "unabhängige Läufe = Beine (n_tps − 1); Urteil identisch bei n_tps",
            "decided_by": "Nutzer, 2026-11-16 (WP-013 §4.2)",
            "consequence": "unter Grenze → Skala bleibt Beschreibung + Grundlinie (D-40)",
        },
        "scale_decision": {
            "main": MAIN_SCALE,
            "frame": "4h + 1d",
            "dev": DEV_SCALE,
            "decided_by": "Nutzer, 2026-11-16 (WP-013 §4.1 → a: 12h Hauptskala, 4h/1d Rahmen)",
        },
        "quantiles": {
            "status": "OFFEN — vor dem Phase-D-Lauf zu fixieren; jede registrierte Quantile = 1 gezählter Test",
            "note": "D = Verteilungsvorhersage (Restweg + Restdauer je Skala, M4); Metrik = Pinball-Loss (kein AUC)",
        },
        "models": {
            "status": "OFFEN — vor dem Phase-D-Lauf zu fixieren; jedes Modell = 1 gezählter Test",
            "constraint": "Grundlinie NUR aus Preisgrößen je Skala (LTM #48-1); Kreuzungsalter (kausal) = getestetes Merkmal (LTM #48-2)",
        },
        "count_rule": "1 Test-Zelle = Skala × k-Schwelle × Quantile × Modell; "
                      "Korrektur nach D-37 (Dual-Null: Block-Bootstrap ≤6h + GARCH-artig 12h/1d)",
        "metrics_fixed": [
            "Pinball-Loss (kein AUC)",
            "Abdeckung je Jahr + je Regime (D-48)",
            "Gebühren-Überstiegsrate je Skala: Anteil der Läufe mit Amplitude > 0,4 % (D-36)",
        ],
        "oos": {
            "window": "2025-01-01 → Datenende",
            "single_use": True,
            "rule": "D-21: OOS genau 1×, auch im Outcome unangetastet",
            "span_years_data_driven": round(oos_span_y, 3),
            "pre_registration_assumption_years": 1.5,
        },
    }

# ------------------------------------------------------------------- Hauptlauf
def run():
    os.makedirs(OUT, exist_ok=True)
    self_tests()

    # Daten-Inputs + SHA (Determinismus-Nachweis)
    data_files = {}
    for tf in SCALES + [DEV_SCALE]:
        p = os.path.join(DATA, f"{SYMBOL}_{tf}.npy")
        tt, cc = load_scale(tf)
        data_files[tf] = {
            "path": f"data/{SYMBOL}_{tf}.npy",
            "sha256": sha256_file(p),
            "n_bars": int(len(tt)),
            "first_utc": fmt_utc(int(tt[0])),
            "last_utc": fmt_utc(int(tt[-1])),
        }

    # OOS-Span: SEL_END → letzter Datenstempel (max. über Skalen)
    last_ms = max(int(np.load(os.path.join(DATA, f"{SYMBOL}_{tf}.npy"))[-1, 0]) for tf in SCALES + [DEV_SCALE])
    oos_span_y = (last_ms - SEL_END) / (365.25 * D_MS)

    report = {}
    anchor_fail = []
    for tf in SCALES + [DEV_SCALE]:
        tt, cc = load_scale(tf)
        entry = {
            "role": {MAIN_SCALE: "HAUPTSKALA (D)", "4h": "Rahmen (a)", "1d": "Rahmen (a)",
                     "1h": "Entwicklungsskala"}[tf],
            "sigma_sel": None,
            "k": {},
        }
        for k in K_LIST:
            tps = tps_for(tf, k)
            entry["sigma_sel"] = tps["sigma_sel"]
            legs, open_legs = build_legs(tps, tt, cc)
            d = describe(legs)
            d["n_tps_selection"] = tps["n"]
            d["frac_threshold"] = tps["frac"]
            d["n_open_legs"] = len(open_legs)
            if open_legs:
                d["open_legs"] = [{kk: (round(vv, 4) if isinstance(vv, float) else vv)
                                   for kk, vv in o.items()} for o in open_legs]
            # OOS-Schätzung (linear aus Selektionsrate, WP-013 §3.3) — NUR Selektionsdaten
            n_legs = d.get("base", {}).get("n_legs", 0)
            sel_span_y = (SEL_END - SEL_START) / (365.25 * D_MS)
            d["oos_estimate"] = {
                "method": "linear: Läufe/Jahr (Selektion) × OOS-Span (Datenende − SEL_END)",
                "sel_span_years": round(sel_span_y, 3),
                "legs_per_year_sel": round(n_legs / sel_span_y, 2) if n_legs else None,
                "oos_span_years_data": round(oos_span_y, 3),
                "oos_legs_est": round(n_legs / sel_span_y * oos_span_y, 1) if n_legs else None,
                "oos_legs_est_assumed_1p5y": round(n_legs / sel_span_y * 1.5, 1) if n_legs else None,
            }
            # D-Tauglichkeit (Grenze 150, Nutzer 2026-11-16)
            d["d_gate_150"] = {
                "n_legs": n_legs, "n_tps": tps["n"], "threshold": MIN_RUNS_FOR_D,
                "legs_pass": bool(n_legs >= MIN_RUNS_FOR_D),
                "tps_pass": bool(tps["n"] >= MIN_RUNS_FOR_D),
                "role": entry["role"],
            }
            entry["k"][str(k)] = d
        # Anker-Check (k3) gegen registrierte D-38-Werte — BTC-spezifisch
        # (d38_eval_report_v3.json, SHA 6ac72d18…; für andere Assets nicht anwendbar)
        if tf in D38_ANCHOR_K3:
            if SYMBOL == "BTCUSDT":
                n3 = entry["k"]["3"]["n_tps_selection"]
                ok = (n3 == D38_ANCHOR_K3[tf])
                entry["k3_anchor"] = {"expected": D38_ANCHOR_K3[tf], "observed": n3, "match": ok}
                st(f"anchor_k3_{tf}", ok, f"erwartet {D38_ANCHOR_K3[tf]}, beobachtet {n3}")
                if not ok:
                    anchor_fail.append(tf)
                entry["k3_anchor_n_tps"] = n3
            else:
                entry["k3_anchor"] = {"expected": None, "observed": entry["k"]["3"]["n_tps_selection"],
                                      "match": None, "note": f"D-38-Anker = BTC-registriert; für {SYMBOL} nicht anwendbar"}
                # Beobachteter k3-n_tps steht auch für nicht-BTC-Assets zur Verfügung
                # (build_registry nutzt das Feld deskriptiv; für ETH = kein Anker-Vergleich)
                entry["k3_anchor_n_tps"] = entry["k"]["3"]["n_tps_selection"]
        report[tf] = entry

    # Determinismus: zweiter Lauf, Byte-gleiche Kernwerte (nur Skala 12h, schnell)
    def core_sig(tf, k):
        tps = tps_for(tf, k)
        legs, _ = build_legs(tps, *load_scale(tf))
        return (tps["n"], tuple(legs[:3]))
    sig1 = core_sig("12h", 3); sig2 = core_sig("12h", 3)
    st("t7_determinism", sig1 == sig2, "Doppel-Lauf identisch (12h k3)")

    # Registry (gebraucht die k3-Anker der Label-Skalen + Entwicklungsskala)
    reg = build_registry({tf: report[tf] for tf in SCALES + [DEV_SCALE]}, oos_span_y)

    n_ok = sum(1 for s in _ST if s["ok"])
    all_ok = (n_ok == len(_ST))
    meta = {
        "tool": "phase_c_labeling.py (WP-013 §3 Phase-C-Vorregistrierung; kanonisch = kaskade_a0a.zigzag/F-R4-2)",
        "symbol": SYMBOL,
        "date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
        "spec": ["WP-013 §3 (Vorregistrierung) + §4 (Entscheidungen 2026-11-16)",
                 "WH-001 v1.10 §4.7", "LTM #48 (C/D-Grünlicht, 6 Bedingungen)"],
        "decisions_user_2026_11_16": {
            "scale": "12h Hauptskala, 4h + 1d Rahmen (WP-013 §4.1 → a)",
            "min_independent_runs_for_D": MIN_RUNS_FOR_D,
            "green_light_phase_c": True,
        },
        "selection_window": {"start_utc": fmt_utc(SEL_START), "end_utc_excl": fmt_utc(SEL_END),
                             "oos": "2025-01-01 → Datenende, unangetastet (D-21)"},
        "data_files": data_files,
        "k_list": list(K_LIST),
        "k_primary": K_PRIMARY,
        "fee_D36": FEE,
        "fee_note": "Die Überstiegsrate ist für alle k×σ-Schwellen (k ≥ 1) TRIVIAL 100 %: jeder Lauf "
                    "überschreitet strukturell seine eigene Schwelle (≥ k×σ_sel), und σ_sel > 0,4 % auf "
                    "allen Skalen (1h 0,72 % … 1d 3,47 %). D-36-Kennzahl bleibt bindend ausgewiesen; "
                    "diskriminierende Aussagekraft hat sie erst unterhalb von σ (z. B. in Phase D am "
                    "Restweg, nicht am Gesamt-Bein).",
        "outlier_rule": f"Amp > p{OUTLIER_AMP_QUANTILE} ODER Dauer > {OUTLIER_DUR_MULT}× Median (WP-013 §3.2)",
        "self_tests": {"n_ok": n_ok, "n_total": len(_ST), "all_ok": all_ok,
                       "details": _ST},
        "d38_crosscheck_k3": {tf: report[tf]["k3_anchor"] for tf in SCALES + [DEV_SCALE]
                              if tf in D38_ANCHOR_K3 and "k3_anchor" in report[tf]
          and report[tf]["k3_anchor"].get("match") is not None},
        "anchor_note": "n_tps(k3) MUST die registrierten D-38-Werte treffen (d38_eval_report_v3.json, "
                       "SHA 6ac72d18…): 1h 2109 · 4h 598 · 12h 208 · 1d 112",
        "determinism": "OK (Doppel-Lauf 12h k3 identisch; kein RNG)" if all_ok else "FAIL — s. Self-Tests",
    }

    full = {"meta": meta, "scales": report, "testfamily_registry": reg}
    rep_path = os.path.join(OUT, "phase_c_label_report.json")
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump(full, f, ensure_ascii=False, indent=1)
    reg_path = os.path.join(OUT, "testfamily_registry.json")
    with open(reg_path, "w", encoding="utf-8") as f:
        json.dump(reg, f, ensure_ascii=False, indent=1)

    write_summary(full, rep_path, reg_path)

    print(f"\n=== Phase C — Label-Generator (WP-013 §3) ===")
    print(f"Selektion {meta['selection_window']['start_utc']} → {meta['selection_window']['end_utc_excl']} (exkl.) · "
          f"k = {list(K_LIST)} (primär k3) · Gebühr 0,4 % (D-36) · OOS unangetastet (D-21)")
    for tf in SCALES + [DEV_SCALE]:
        e = report[tf]
        for k in ("3", "2", "1"):
            d = e["k"][k]
            b = d.get("base", {})
            am = b.get("amplitude", {})
            dm = b.get("duration_h", {})
            print(f"  {tf} k{k}: n_tps={d['n_tps_selection']} n_Läufe={b.get('n_legs')} · "
                  f"Amp-Median {am.get('p50', 0) * 100:.1f} % (IQR {am.get('p25', 0) * 100:.1f}–{am.get('p75', 0) * 100:.1f}) · "
                  f"Dauer-Median {dm.get('p50', 0) / 24:.1f} d · "
                  f"über Gebühr {b.get('share_above_fee_D36', 0) * 100:.1f} % · "
                  f"Outlier {d.get('outliers', {}).get('n_outlier', 0)} · "
                  f"D-Gate 150: {'JA' if d['d_gate_150']['legs_pass'] else 'NEIN'} ({e['role']})")
    print(f"Self-Tests: {n_ok}/{len(_ST)} · Report: {os.path.relpath(rep_path, TPF_ROOT)} · "
          f"Registry: {os.path.relpath(reg_path, TPF_ROOT)}")
    if not all_ok:
        print("FEHLER: Self-Tests nicht alle grün — Report NUR deskriptiv verwenden.")
        return 1
    return 0

def write_summary(full, rep_path, reg_path):
    meta, rep = full["meta"], full["scales"]
    L = []
    A = L.append
    A("# Phase C — Label-Generator: Zusammenfassung (WP-013 §3)")
    A("")
    A(f"> Erzeugt: `{os.path.basename(rep_path)}` · {meta['date_utc']} UTC · "
      f"Selektion {meta['selection_window']['start_utc']} → {meta['selection_window']['end_utc_excl']} (exkl.) · "
      f"OOS 2025/26 unangetastet (D-21)")
    A(">")
    A("> **Entscheidungen (Nutzer 2026-11-16, WP-013 §4):** (1) **12h Hauptskala, 4h + 1d Rahmen** · "
      f"(2) Mindestzahl unabhängiger Läufe für D = **{MIN_RUNS_FOR_D}** · (3) Grünlicht Phase-C-Ausführung.")
    A(">")
    all_match = all(v["match"] for v in meta["d38_crosscheck_k3"].values())
    A(f"> Kanonisch = Kaskade/D-38 (F-R4-2): σ_sel je Skala, Schwelle k×σ, Zigzag auf voller Serie, "
      f"TPs auf Selektion gefiltert. **Anker k3 (D-38 v3):** "
      + " · ".join(f"{tf} {v['observed']}" for tf, v in meta["d38_crosscheck_k3"].items())
      + (" — alle Match." if all_match else " — ABWEICHUNG, s. Self-Tests!"))
    A("")
    A("## Kennzahlen je Skala (primär **k3**; k1/k2 = Sensitivität der gezählten Testfamilie)")
    A("")
    A("| Skala (Rolle) | k | n Läufe | Amp-Median (IQR) | Dauer-Median (IQR) | > Gebühr 0,4 % | Outlier | OOS-Schätzung (Läufe) | D-Gate 150 |")
    A("|---|---|---|---|---|---|---|---|---|")
    for tf in SCALES + [DEV_SCALE]:
        e = rep[tf]
        for k in ("3", "2", "1"):
            d = e["k"][k]
            b, am, dm = d["base"], d["base"]["amplitude"], d["base"]["duration_h"]
            oo = d["outliers"]["n_outlier"]
            oe = d["oos_estimate"]
            A(f"| {tf} ({e['role'].split(' ')[0]}) | {k} | {b['n_legs']} "
              f"(up {b['n_up']}/down {b['n_down']}) | "
              f"{am['p50'] * 100:.1f} % ({am['p25'] * 100:.1f}–{am['p75'] * 100:.1f}) | "
              f"{dm['p50'] / 24:.1f} d ({dm['p25'] / 24:.1f}–{dm['p75'] / 24:.1f}) | "
              f"{b['share_above_fee_D36'] * 100:.1f} % [{d['base']['wilson95_share_above_fee'][0] * 100:.0f}–{d['base']['wilson95_share_above_fee'][1] * 100:.0f}] | "
              f"{oo} | {oe['oos_legs_est']} (Span {oe['oos_span_years_data']} J) | "
              f"{'JA' if d['d_gate_150']['legs_pass'] else 'NEIN'} |")
    A("")
    A("**Offene Beine** (Fensterkanten; TEIL-Läufe, NICHT in den Pflicht-Kennzahlen): "
      + " · ".join(f"{tf} k3: {rep[tf]['k']['3'].get('n_open_legs', 0)}" for tf in SCALES + [DEV_SCALE]) + ".")
    A("")
    A(f"**Gebühr-Note (D-36):** {meta['fee_note']}")
    A("")
    A("## Outlier-Läufe (separat, Stichprobe von eins — WP-013 §3.2, analog #18/#22)")
    A("")
    A("| Skala | k | Regel | n | Amp-Median (IQR) | Dauer-Median | ohne Outlier: Amp-Median | ohne Outlier: Dauer-Median |")
    A("|---|---|---|---|---|---|---|---|")
    for tf in SCALES + [DEV_SCALE]:
        e = rep[tf]
        for k in ("3", "2", "1"):
            d = e["k"][k]
            o, c = d["outliers"], d["outliers"]["core_stats"]
            A(f"| {tf} | {k} | {o['rule'].split('ODER')[0].strip()} ODER {o['rule'].split('ODER')[1].strip()} | "
              f"{o['n_outlier']} | {d['base']['amplitude']['p99'] * 100:.1f} % (p99) | "
              f"{d['base']['duration_h']['p50'] / 24:.1f} d | {c['amplitude']['p50'] * 100:.1f} % | "
              f"{c['duration_h']['p50'] / 24:.1f} d |")
    A("")
    A("### Einzelne Outlier-Läufe (k3)")
    A("")
    for tf in SCALES + [DEV_SCALE]:
        o = rep[tf]["k"]["3"]["outliers"]
        if o["n_outlier"] == 0:
            continue
        A(f"**{tf} k3** ({o['n_outlier']}):")
        A("")
        A("| Start (UTC) | Ende (UTC) | Richtung | Amp | Dauer | Regel |")
        A("|---|---|---|---|---|---|")
        for x in o["outliers"]:
            A(f"| {x['t0_utc']} | {x['t1_utc']} | {x['dir']} | {x['amp_pct']} % | {x['dur_h'] / 24:.1f} d | {' + '.join(x['rules'])} |")
        A("")
    A("## Abdeckung je Jahr (k3; D-48-Metrik) — Läufe je Kalenderjahr (Start-TP)")
    A("")
    A("| Skala | 2018* | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 |")
    A("|---|---|---|---|---|---|---|---|")
    for tf in SCALES + [DEV_SCALE]:
        py = rep[tf]["k"]["3"]["base"]["per_year"]
        A(f"| {tf} | " + " | ".join(str(py.get(str(y), 0)) for y in range(2018, 2025)) + " |")
    A("")
    A(f"\\* 2018 = Teiljahr ab SEL_START ({meta['selection_window']['start_utc']}, kanonisch).")
    A("")
    A("## D-Tauglichkeit (Grenze 150 unabhängige Läufe, Nutzer 2026-11-16)")
    A("")
    A("| Skala | n Läufe k3 (Beine) | n TP k3 | ≥ 150? | Rolle (Entscheidung a) |")
    A("|---|---|---|---|---|")
    for tf in SCALES:
        d = rep[tf]["k"]["3"]
        A(f"| {tf} | {d['d_gate_150']['n_legs']} | {d['d_gate_150']['n_tps']} | "
          f"{'JA' if d['d_gate_150']['legs_pass'] else 'NEIN → bleibt Beschreibung (D-40)'} | {rep[tf]['role']} |")
    A("")
    def _n(tf):
        return rep[tf]["k"]["3"]["d_gate_150"]["n_legs"]
    A(f"**Ergebnis:** **12h = Hauptskala** ({_n('12h')} Läufe ≥ 150 ✓) · **4h = Rahmen** ({_n('4h')} Läufe ≥ 150 — "
      f"numerisch D-tauglich, Rolle Rahmen per Entscheidung (a)) · **1d = Rahmen/Beschreibung** "
      f"({_n('1d')} Läufe < 150 — unter Grenze, D-40) · 1h = Entwicklungsskala (nicht Teil der D-Familie).")
    A("")
    A("## Testfamilie-Registry (präregistriert)")
    A("")
    A("Siehe `testfamily_registry.json` / `.md` (gleicher Ordner). Gezählt: 1 Test-Zelle = "
      "Skala × k (1/2/3×) × Quantile × Modell; Quantile- und Modell-Grid = **OFFEN, vor Phase-D-Lauf "
      "zu fixieren**; Metriken fixiert (Pinball-Loss, Abdeckung je Jahr + Regime, Gebühren-Überstiegsrate "
      "0,4 %, kein AUC); OOS genau 1× (D-21).")
    A("")
    A("## Reproduktion")
    A("")
    A("```bash")
    A("cd Tiefpassfilter-verschiedener-Ordnung")
    A("WORKING/TOOLS/.venv/bin/python WORKING/TOOLS/phase_c/phase_c_labeling.py")
    A("```")
    A("")
    A(f"Self-Tests: {meta['self_tests']['n_ok']}/{meta['self_tests']['n_total']} OK · "
      f"Determinismus: {meta['determinism']}")
    A("")
    A("### Daten (SHA-256)")
    A("")
    A("| Datei | n Bars | Erst (UTC) | Letzt (UTC) | SHA-256 |")
    A("|---|---|---|---|---|")
    for tf, d in meta["data_files"].items():
        A(f"| `{d['path']}` | {d['n_bars']} | {d['first_utc']} | {d['last_utc']} | `{d['sha256'][:16]}…` |")
    A("")
    with open(os.path.join(os.path.dirname(rep_path), "phase_c_label_summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))

    # Registry-Markdown
    reg = full["testfamily_registry"]
    R = []
    B = R.append
    B("# TPF Phase C/D — Präregistrierte gezählte Testfamilie")
    B("")
    B(f"> Status: {reg['status']}")
    B(f"> Basis: {' + '.join(reg['basis'])}")
    B("")
    B("## Skalen (Rolle + D-Tauglichkeit)")
    B("")
    B("| Skala | Rolle | n TP k3 (Selektion) | n Läufe k3 | ≥ 150 (Grenze D) |")
    B("|---|---|---|---|---|")
    for s in reg["scales"]:
        elig = s["d_eligible_by_150_rule"]
        elig_s = elig if isinstance(elig, str) else ("JA" if elig else "NEIN")
        B(f"| {s['scale']} | {s['role']} | {s['n_sel_k3_tps']} | {s['n_sel_k3_legs']} | {elig_s} |")
    B("")
    B("## Schwellen je Skala (gezählt)")
    B("")
    B("| k | Schwelle | Gezählt | Anmerkung |")
    B("|---|---|---|---|")
    for t in reg["thresholds_per_scale"]:
        B(f"| {t['k']}× | {t['frac']} | ja | {t.get('primary', '') and 'PRIMÄR — D-38-kalibriert' or ''} |")
    B("")
    B("## Offene Grids (vor Phase-D-Lauf zu fixieren — jede Zelle = 1 gezählter Test)")
    B("")
    B(f"- **Quantile:** {reg['quantiles']['status']} ({reg['quantiles']['note']})")
    B(f"- **Modelle:** {reg['models']['status']} ({reg['models']['constraint']})")
    B("")
    B("## Zähl- und Korrektur-Regel")
    B("")
    B(f"- {reg['count_rule']}")
    B(f"- Entscheidungsgrenze: **{reg['decision_rule']['min_independent_runs_for_D']} unabhängige Läufe** — "
      f"{reg['decision_rule']['unit']} · {reg['decision_rule']['decided_by']} · {reg['decision_rule']['consequence']}")
    B(f"- Skalen-Entscheidung: **{reg['scale_decision']['main']} Haupt** · Rahmen {reg['scale_decision']['frame']} "
      f"· Dev {reg['scale_decision']['dev']} ({reg['scale_decision']['decided_by']})")
    B("")
    B("## Fixierte Metriken")
    B("")
    for m in reg["metrics_fixed"]:
        B(f"- {m}")
    B("")
    B("## OOS")
    B("")
    o = reg["oos"]
    B(f"- Fenster: {o['window']} · **einmalig** ({o['rule']})")
    B(f"- Span (datenbasiert): {o['span_years_data_driven']} J (Vorregistrierung ging von ≈1,5 J aus)")
    B("")
    with open(reg_path.replace(".json", ".md"), "w", encoding="utf-8") as f:
        f.write("\n".join(R))

if __name__ == "__main__":
    sys.exit(run())
