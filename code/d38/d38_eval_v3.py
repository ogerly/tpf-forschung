#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
D-38-Auswertung v3 — Bestätigungsauswertung 2026-11-15 (WP-012 §7.3, §8.2/§8.3).

LOGIK = d38_eval_v2.py 1:1 UNVERÄNDERT (gleiche Funktion, gleiche Seeds, gleiche
Kontrollen, gleiche X-Regel). Einzige Änderungen: Report-Zieldatei
(`d38_eval_report_v3.json` statt `d38_eval_report_v2.json` — die v2-Report-Datei
mit dem 18-Läufer-Zwischenstand bleibt unverändert bestehen) + Meta-/Status-Texte.
Grundlage: `out/d38-markings.json` mit 32 LÄUFEN (Nutzer #19–#32 vom 2026-11-15,
Span 2018-03 → 2024-12 = §8.2 „Markierung 2021–24 auf zwei Zoomstufen = Bestätigung").

D-38-Auswertung v2 — nach Claude.ai-Review 2026-11-15 (WP-012 §7).

Änderungen vs. v1 (bindend, Review/Nachrichten an den Agenten):
  - „Mitte" GESTRIChEN (Punkt mitten im Lauf ist kein Wendepunkt — keine Aussagekraft).
  - RICHTUNG wird beim Matching erzwungen (up-Lauf → Auto-Hoch, down-Lauf → Auto-Tief).
  - KONTROLLEN (Null-Modell): Nutzer-Enden um zufällige Tage verschoben (±1–30 d, Seed 42-basiert)
    + zufällige Zeitpunkte — gleiche Kriterien → Zufalls-Trefferquote (Wilson-95-%-CI).
  - PRECISION je Skala: Anteil der Auto-Wendepunkte im Mark-Span OHNE Nutzer-Markierung
    (Gegenrichtung zu v1, das nur Recall gemessen hatte).
  - RELATIVE Abweichungen: ΔPreis als Anteil der Lauf-Amplitude, ΔZeit als Anteil der Lauf-Dauer
    (deskriptiv — X selbst bleibt die vorab fixierte absolute Regel).
  - WILSON-95-%-Intervalle für alle Raten (n = 14 ist klein — v1-Prozentwerte ohne CI zurückgenommen).
  - MULTI-SCALE: 1h, 4h, 6h, 12h, 1d (jeweils k2 = 2×Std und k3 = 3×Std der Selection-Retours).
  - LAUF-AMPLITUDEN + DAUERN ausgewiesen (Median ≈ 31 %, ≈ 14 d — Review-Befund) + Kette-Analyse
    (geteilte Grenzen → weniger unabhängige Läufe).
  - STICHHOHNEN je Skala: n Auto-Wendepunkte (Selektion), mediane Beindauer je Skala.
  - NEUTRALES Kalibrierungs-Grid (1d, τ in % und σ_1d-Einheiten): welche Schwelle reproduziert die
    Nutzer-Kette in Anzahl + Lage? — NUTZUNG: Kalibrierung 2018–19, Bestätigung NUR auf neuen
    Markierungen 2020–2024. Keine Nachsteuerung, keine „beste"-Auswahl durch den Agenten.
  - X = ±1,0 % UND ±24 h: **VORAB FIXIERT** (WP-012 §2/§3, 2026-11-14 — vor Markierung UND vor
    jeder Auswertung; v1 hat X nicht nachträglich angefasst).
  - ZURÜCKGENOMMEN (v1-Aussagen, nicht bei n = 14 belastbar): „3× bestätigt", „1× nicht
    unterstützt", „Böden werden schlechter getroffen" (Fisher p ≈ 0,19, mit Jahr vermischt).
  - Befund neu: Nutzer-Läufe ≈ 1d-Skala (Median 14 d / 31 %), NICHT 1h (Auto-1h-Bein ≈ 16 h).

Deterministisch: Seed 42 (Kontrollen: feste Sub-Seed je Zelle), OMP=1, SHA-256 der Inputs,
Self-Tests (6), Determinismus-Check. OOS 2025/26 unangetastet (D-21).
IN : out/d38-markings.json · data/BTCUSDT_{1h,4h,6h,12h,1d}.npy
OUT: out/d38/d38_eval_report_v3.json + deutsche Zusammenfassung
"""
import hashlib
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np

os.environ["OMP_NUM_THREADS"] = "1"
SEED = 42

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
TPF_ROOT = os.path.abspath(os.path.join(TOOLS_DIR, "..", "..", ".."))
sys.path.insert(0, os.path.abspath(os.path.join(TOOLS_DIR, "..")))
from kaskade_a0a import zigzag, SEL_START, SEL_END, ZIGZAG_K, ZIGZAG_K_SENS  # noqa: E402

DATA = os.path.join(TPF_ROOT, "data")
OUT = os.path.join(TPF_ROOT, "out", "d38")
MARKS_FILE = os.path.join(TPF_ROOT, "out", "d38-markings.json")

X_PRICE = 0.01            # ±1,0 % (VORAB FIXIERT, WP-012 §2)
X_TIME_H = 24.0           # ±24 h  (VORAB FIXIERT, WP-012 §2)
H_MS = 3_600_000
D_MS = 86_400_000
SCALES = ["1h", "4h", "6h", "12h", "1d"]
K_LIST = (ZIGZAG_K, ZIGZAG_K_SENS)   # (3, 2)
B_TRIALS = 1000           # Kontroll-Iterationen je Zelle (Skala×k)
CALIB_GRID_PCT = [1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0, 15.0]

# ---------------------------------------------------------------- Self-Tests
_ST = []
def st(name, cond, detail=""):
    _ST.append((name, bool(cond), detail))
    if not cond:
        print(f"  [SELFTEST FAIL] {name}: {detail}")

def wilson(k, n, z=1.96):
    """Wilson-95-%-Intervall für Binomialrate k/n."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * ((p * (1.0 - p) / n + z * z / (4.0 * n * n)) ** 0.5) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))

def self_tests():
    c = np.array([100.0, 110.0, 120.0, 105.0, 95.0, 100.0])
    tp_i, tp_d = zigzag(c, 0.05)
    st("t1_zigzag_known", list(tp_i) == [2, 4] and list(tp_d) == [1, -1], f"{list(tp_i)}/{list(tp_d)}")
    lo, hi = wilson(0, 14)
    st("t2_wilson_bounds", lo == 0.0 and 0.2 < hi < 0.3, f"wilson(0/14)=({lo},{hi})")
    lo2, hi2 = wilson(14, 14)
    st("t2b_wilson_full", hi2 == 1.0 and 0.7 < lo2 < 0.9, f"wilson(14/14)=({lo2},{hi2})")
    lo3, hi3 = wilson(7, 14)
    st("t2c_wilson_sym", abs(lo3 + hi3 - 1.0) < 1e-9, f"({lo3},{hi3})")
    s = "2019-03-14 08:00"
    ms = int(datetime(2019, 3, 14, 8, 0, tzinfo=timezone.utc).timestamp() * 1000)
    st("t3_parse_roundtrip",
       datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M") == s, "")
    # t4: Richtung-Enforcement: HIGH muss gewählt werden, auch wenn ein LOW ZEITLICH NÄHER liegt
    tp_ts = np.array([95, 110], dtype=np.int64)   # High bei 95, Low bei 110
    tp_dir = np.array([1, -1])
    t_user = 105                                   # Low ist näher (5) als High (10)
    m = tp_dir == 1                                # up-Lauf → nur Highs
    tsd = tp_ts[m]
    i = int(np.searchsorted(tsd, t_user))
    i0, i1 = max(0, i - 1), min(len(tsd) - 1, i)
    pick = i0 if (t_user - tsd[i0]) <= (tsd[i1] - t_user) else i1
    st("t4_direction_enforced", tp_dir[m][pick] == 1 and int(tsd[pick]) == 95,
       f"pick={pick} ts={int(tsd[pick])} (erwartet High bei 95, obwohl Low bei 110 näher)")
    # t5: nearest-Tie -> niedrigerer Index
    ts = np.array([10, 20, 30])
    i = np.searchsorted(ts, 15)
    i0, i1 = max(0, i - 1), min(len(ts) - 1, i)
    pick = i0 if (15 - ts[i0]) <= (ts[i1] - 15) else i1
    st("t5_tie_lower_idx", pick == 0, f"pick={pick}")

# ---------------------------------------------------------------- Helfer
def parse_utc(s):
    if not s:
        return None
    try:
        return int(datetime.strptime(str(s).strip(), "%Y-%m-%d %H:%M")
                   .replace(tzinfo=timezone.utc).timestamp() * 1000)
    except ValueError:
        return None

def fmt_utc(ms):
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M")

def pct(vals, qs=(10, 25, 50, 75, 90)):
    if len(vals) == 0:
        return {f"p{q}": None for q in qs}
    v = np.sort(np.asarray(vals, dtype=np.float64))
    return {f"p{q}": round(float(np.percentile(v, q)), 4) for q in qs}

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def load_scale(tf):
    d = np.load(os.path.join(DATA, f"BTCUSDT_{tf}.npy"))
    return d[:, 0].astype(np.int64), d[:, 1].astype(np.float64)

def auto_tps(tf):
    """Auto-Wendepunkte einer Skala: k×Std(Selection-Retours, ddof=1) (F-R4-2, identisch Kaskade)."""
    tt, cc = load_scale(tf)
    m_sel = (tt[1:] >= SEL_START) & (tt[:-1] < SEL_END)
    sd = float(np.std(cc[1:][m_sel] / cc[:-1][m_sel] - 1.0, ddof=1))
    out = {}
    for k in K_LIST:
        frac = k * sd
        tp_i, tp_d = zigzag(cc, frac)
        ms = (tt[tp_i] >= SEL_START) & (tt[tp_i] < SEL_END)
        tp_i, tp_d = tp_i[ms], tp_d[ms]
        order = np.argsort(tt[tp_i], kind="stable")
        out[k] = {"frac": round(float(frac), 6), "n": int(len(tp_i)),
                  "ts": tt[tp_i][order].astype(np.int64),
                  "price": cc[tp_i][order].astype(np.float64),
                  "dir": tp_d[order].astype(np.int8)}
        # mediane Beindauer (Abstand aufeinanderfolgender Wendepunkte)
        if len(tp_i) > 1:
            legs = np.diff(tt[tp_i][order]) / H_MS
            out[k]["median_leg_h"] = round(float(np.median(legs)), 2)
    return out, sd

def price_at(series_ts, series_p, t):
    i = int(np.searchsorted(series_ts, t))
    i0, i1 = max(0, i - 1), min(len(series_ts) - 1, i)
    return float(series_p[i0 if abs(series_ts[i0] - t) <= abs(series_ts[i1] - t) else i1])

def nearest_dir(tps, dir_val, t_user, p_user):
    """Nächster Auto-WP der geforderten Richtung (up→+1, down→-1); Tie → niedrigerer Index."""
    m = tps["dir"] == dir_val
    ts, pp = tps["ts"][m], tps["price"][m]
    if len(ts) == 0:
        return None
    i = int(np.searchsorted(ts, t_user))
    i0, i1 = max(0, i - 1), min(len(ts) - 1, i)
    pick = i0 if (t_user - ts[i0]) <= (ts[i1] - t_user) else i1
    dt_h = (float(ts[pick]) - t_user) / H_MS
    dp = abs(float(pp[pick]) - p_user) / p_user
    return {"ts": int(ts[pick]), "t_utc": fmt_utc(int(ts[pick])),
            "dir": "high" if dir_val == 1 else "low",
            "d_time_h": round(dt_h, 3), "abs_time_h": round(abs(dt_h), 3),
            "d_price_pct": round(dp * 100, 4),
            "within_24h": bool(abs(dt_h) <= X_TIME_H),
            "agree_abs": bool(abs(dt_h) <= X_TIME_H and dp <= X_PRICE)}

# ---------------------------------------------------------------- Lauf-Objekte
def build_runs(marks, tt1h, cc1h):
    rows = []
    for i, m in enumerate(marks):
        t_s, t_e = parse_utc(m["start"]), parse_utc(m["ende"])
        p_s, p_e = price_at(tt1h, cc1h, t_s), price_at(tt1h, cc1h, t_e)
        amp = abs(p_e - p_s) / p_s
        dur_h = (t_e - t_s) / H_MS
        rows.append({"nr": m.get("nr", i + 1), "start": m["start"], "ende": m["ende"],
                     "t_start": t_s, "t_end": t_e, "p_start": round(p_s, 2), "p_end": round(p_e, 2),
                     "direction": "up" if p_e > p_s else "down",
                     "dir_val": 1 if p_e > p_s else -1,
                     "amp_pct": round(amp * 100, 2), "dur_h": round(dur_h, 2)})
    return rows

def chain_stats(runs):
    bounds = sorted({r["t_start"] for r in runs} | {r["t_end"] for r in runs})
    breaks = sum(1 for a, b in zip(runs, runs[1:]) if a["t_end"] != b["t_start"])
    return {"n_runs": len(runs), "n_distinct_boundaries": len(bounds), "n_chain_breaks": breaks,
            "note": "geteilte Grenzen (Kette) → unabhängige Information < Anzahl Läufe; "
                    "getrennte Kettensegmente = n_chain_breaks + 1"}

# ---------------------------------------------------------------- Auswertung
def eval_observed(runs, auto):
    """Primär: jedes Nutzer-ENDE gegen den nächsten Auto-WP GLEICHER RICHTUNG (je Skala, je k).
    Ohne „Mitte" (Review v2). Absolute X (vorab fixiert) + relative Abweichungen (deskriptiv)."""
    res = {}
    for tf in SCALES:
        for k in K_LIST:
            tps = auto[tf][k]
            per_run = []
            for r in runs:
                ne = nearest_dir(tps, r["dir_val"], r["t_end"], r["p_end"])
                if ne is None:
                    continue
                rel_p = ne["d_price_pct"] / r["amp_pct"] * 100 if r["amp_pct"] > 0 else None  # % der Amplitude
                rel_t = ne["abs_time_h"] / r["dur_h"] * 100 if r["dur_h"] > 0 else None      # % der Dauer
                per_run.append({**{"nr": r["nr"], "direction": r["direction"]}, **ne,
                                "rel_of_amp_pct": (round(rel_p, 2) if rel_p is not None else None),
                                "rel_of_dur_pct": (round(rel_t, 2) if rel_t is not None else None)})
            n = len(per_run)
            agree = sum(1 for x in per_run if x["agree_abs"])
            lo, hi = wilson(agree, n)
            res[f"{tf}_k{k}"] = {
                "n": n, "agree_abs_X": agree, "rate": round(agree / n, 4), "wilson95": [lo, hi],
                "within_24h": sum(1 for x in per_run if x["within_24h"]),
                "abs_time_h": pct([x["abs_time_h"] for x in per_run]),
                "abs_price_pct": pct([x["d_price_pct"] for x in per_run]),
                "rel_of_amp_pct": pct([x["rel_of_amp_pct"] for x in per_run if x["rel_of_amp_pct"] is not None]),
                "rel_of_dur_pct": pct([x["rel_of_dur_pct"] for x in per_run if x["rel_of_dur_pct"] is not None]),
                "runs": per_run,
            }
    return res

_CACHE = {}

def eval_precision(runs, auto):
    """Gegenrichtung: Anteil der Auto-WPs im Mark-Span OHNE Nutzer-Markierung (je Skala, je k)."""
    t_min = min(r["t_start"] for r in runs)
    t_max = max(r["t_end"] for r in runs)
    res = {}
    for tf in SCALES:
        for k in K_LIST:
            tps = auto[tf][k]
            m = (tps["ts"] >= t_min) & (tps["ts"] <= t_max)
            ts, pp, dd = tps["ts"][m], tps["price"][m], tps["dir"][m]
            n = int(m.sum())
            if n == 0:
                res[f"{tf}_k{k}"] = {"n_tp_span": 0}
                continue
            # je Auto-WP: trifft er X-Fenster EINES Nutzer-Ends gleicher Richtung?
            hit = np.zeros(n, dtype=bool)
            for r in runs:
                mdir = dd == r["dir_val"]
                dt_ok = np.abs(ts - r["t_end"]) <= X_TIME_H * H_MS
                dp_ok = np.abs(pp - r["p_end"]) / r["p_end"] <= X_PRICE
                hit |= (mdir & dt_ok & dp_ok)
            matched = int(hit.sum())
            res[f"{tf}_k{k}"] = {"n_tp_span": n, "matched_by_user": matched,
                                 "precision": round(matched / n, 4),
                                 "share_auto_without_mark": round(1.0 - matched / n, 4),
                                 "span": [fmt_utc(t_min), fmt_utc(t_max)]}
    return res

def eval_controls(runs, auto, scale_tf):
    """Null-Modell (gleiche Kriterien X + Richtung-Enforcement):
    (a) verschobene Enden: t_end ± U(1..30 d)  (b) zufällige Zeitpunkte in der Selektion.
    Deterministisch: Seed je Zelle = 10000 + zelle*17 + art (fix, dokumentiert)."""
    out = {}
    tt, cc = _CACHE.setdefault(scale_tf, load_scale(scale_tf))
    for k in K_LIST:
        tps = auto[scale_tf][k]
        hi = tps["dir"] == 1
        ts_hi, pp_hi = tps["ts"][hi], tps["price"][hi]
        ts_lo, pp_lo = tps["ts"][~hi], tps["price"][~hi]
        def hit_rate(T, P, dirv):
            """T: (B,) Zeiten, P: (B,) Preise, dirv: (B,) ±1. Vectorisiert."""
            hits = 0
            for d in (1, -1):
                sel = dirv == d
                if not sel.any():
                    continue
                ts, pp = (ts_hi, pp_hi) if d == 1 else (ts_lo, pp_lo)
                if len(ts) == 0:
                    continue
                Td, Pd = T[sel], P[sel]
                i = np.searchsorted(ts, Td)
                i0 = np.clip(i - 1, 0, len(ts) - 1)
                i1 = np.clip(i, 0, len(ts) - 1)
                d0 = np.abs(ts[i0] - Td)
                d1 = np.abs(ts[i1] - Td)
                pick = np.where(d0 <= d1, i0, i1)
                dt = np.abs(ts[pick] - Td) / H_MS
                dp = np.abs(pp[pick] - Pd) / Pd
                hits += int(((dt <= X_TIME_H) & (dp <= X_PRICE)).sum())
            return hits
        # (a) verschobene Enden
        rng_s = np.random.default_rng(10_000 + K_LIST.index(k) * 17)
        total = hit = 0
        for r in runs:
            sign = rng_s.choice([-1, 1], size=B_TRIALS)
            delta = rng_s.uniform(1.0, 30.0, size=B_TRIALS) * D_MS
            T = r["t_end"] + sign * delta
            P = np.array([price_at(tt, cc, int(t)) for t in T])
            dirv = np.full(B_TRIALS, r["dir_val"])
            total += B_TRIALS
            hit += hit_rate(T, P, dirv)
        rate_s = hit / total if total else 0.0
        lo_s, hi_s = wilson(hit, total)
        # (b) zufällige Zeitpunkte
        rng_r = np.random.default_rng(20_000 + K_LIST.index(k) * 17)
        T = rng_r.integers(SEL_START, SEL_END, size=B_TRIALS)
        P = np.array([price_at(tt, cc, int(t)) for t in T])
        dirv = rng_r.choice([-1, 1], size=B_TRIALS)
        hit_r = hit_rate(T, P, dirv)
        rate_r = hit_r / B_TRIALS
        lo_r, hi_r = wilson(hit_r, B_TRIALS)
        out[k] = {
            "shifted_ends": {"n_trials": total, "hits": hit, "rate": round(rate_s, 4),
                             "wilson95": [lo_s, hi_s], "shift": "±U(1..30 d)"},
            "random_times": {"n_trials": B_TRIALS, "hits": hit_r, "rate": round(rate_r, 4),
                             "wilson95": [lo_r, hi_r]},
        }
    return out

def eval_calib_grid_1d(runs):
    """Neutrales Grid auf 1d: welche Schwelle τ reproduziert die Nutzer-Kette (Anzahl + Lage)?
    NUTZUNG: Kalibrierung 2018–19, Bestätigung NUR auf neuen Markierungen 2020–24 (keine Nachsteuerung)."""
    tt, cc = _CACHE.setdefault("1d", load_scale("1d"))
    m_sel = (tt[1:] >= SEL_START) & (tt[:-1] < SEL_END)
    sigma_1d = float(np.std(cc[1:][m_sel] / cc[:-1][m_sel] - 1.0, ddof=1))
    t_min = min(r["t_start"] for r in runs)
    t_max = max(r["t_end"] for r in runs)
    grid = []
    for tau_pct in CALIB_GRID_PCT:
        tp_i, tp_d = zigzag(cc, tau_pct / 100.0)
        ms = (tt[tp_i] >= SEL_START) & (tt[tp_i] < SEL_END)
        tsi, psi, dsi = tt[tp_i][ms], cc[tp_i][ms], tp_d[ms]
        n_span = int(((tsi >= t_min) & (tsi <= t_max)).sum())
        dts, dps, in24, in1, inX = [], [], 0, 0, 0
        for r in runs:
            m = dsi == r["dir_val"]
            if not m.any():
                continue
            tsd, psd = tsi[m], psi[m]
            i = int(np.searchsorted(tsd, r["t_end"]))
            i0, i1 = max(0, i - 1), min(len(tsd) - 1, i)
            pick = i0 if (r["t_end"] - tsd[i0]) <= (tsd[i1] - r["t_end"]) else i1
            dt = abs(float(tsd[pick]) - r["t_end"]) / H_MS
            dp = abs(float(psd[pick]) - r["p_end"]) / r["p_end"]
            dts.append(dt); dps.append(dp * 100)
            in24 += dt <= X_TIME_H; in1 += dp * 100 <= X_PRICE * 100; inX += (dt <= X_TIME_H and dp <= X_PRICE)
        n = len(dts)
        if n > 1:
            legs = np.diff(np.sort(tsi)) / H_MS
            med_leg = round(float(np.median(legs)), 1)
        else:
            med_leg = None
        grid.append({"tau_pct": tau_pct, "tau_over_sigma_1d": round(tau_pct / (sigma_1d * 100), 2),
                     "n_tp_selection": int(len(tsi)), "n_tp_in_span": n_span,
                     "median_leg_h": med_leg,
                     "med_d_time_h": round(float(np.median(dts)), 2) if dts else None,
                     "med_d_price_pct": round(float(np.median(dps)), 2) if dps else None,
                     "frac_within_24h": round(in24 / n, 3) if n else None,
                     "frac_within_1pct": round(in1 / n, 3) if n else None,
                     "frac_X_abs": round(inX / n, 3) if n else None})
    return {"sigma_1d_pct": round(sigma_1d * 100, 4), "grid": grid,
            "note": "NEUTRAL — keine Auswahl durch Agenten. Kalibrierung 2018–19, "
                    "Bestätigung NUR auf neuen Markierungen 2020–24 (Review 2026-11-15)."}

# ---------------------------------------------------------------- Main
def main():
    self_tests()
    if any(not c for _, c, _ in _ST):
        print("SELF-TESTS FEHLSCHLAGEN"); return 1
    print(f"Self-Tests: {len(_ST)}/{len(_ST)} OK")

    marks_raw = open(MARKS_FILE, encoding="utf-8").read()
    marks = json.loads(marks_raw)
    sha_marks = hashlib.sha256(marks_raw.encode("utf-8")).hexdigest()

    tt1h, cc1h = load_scale("1h")
    runs = build_runs(marks, tt1h, cc1h)
    chain = chain_stats(runs)
    amp = [r["amp_pct"] for r in runs]
    dur = [r["dur_h"] for r in runs]
    run_stats = {
        "amplitude_pct": pct(amp), "dur_h": pct(dur),
        "median_amp_pct": round(float(np.median(amp)), 2),
        "median_dur_h": round(float(np.median(dur)), 1),
        "note": "Befund (Review 2026-11-15): Median ≈ 14 d / 31 % ≈ 1d-Skala (Auto-1d-Bein ~312 h), "
                "NICHT 1h (Auto-1h-Bein ~16 h).",
        "per_run": [{"nr": r["nr"], "direction": r["direction"], "amp_pct": r["amp_pct"],
                     "dur_h": r["dur_h"]} for r in runs],
    }

    auto = {}
    sd_map = {}
    for tf in SCALES:
        auto[tf], sd_map[tf] = auto_tps(tf)

    observed = eval_observed(runs, auto)
    precision = eval_precision(runs, auto)
    controls = {tf: eval_controls(runs, auto, tf) for tf in SCALES}
    calib = eval_calib_grid_1d(runs)

    # Determinismus: beobachtete Teilmenge zweimal
    det = json.dumps(observed, sort_keys=True) == json.dumps(eval_observed(runs, auto), sort_keys=True)
    st("t6_determinism_observed", det, "")
    det_c = json.dumps(controls["1h"], sort_keys=True) == json.dumps(eval_controls(runs, auto, "1h"), sort_keys=True)
    st("t7_determinism_controls", det_c, "")
    if not (det and det_c):
        print("SELF-TEST Determinismus FEHLSCHLAGEN"); return 1

    report = {
        "meta": {
            "tool": "d38_eval_v3.py (WP-012 §7.3 Bestätigung 2026-11-15; LOGIK = d38_eval_v2.py 1:1 unverändert — nur Report-Ziel + Meta-Texte)",
            "date_utc": "2026-11-15",
            "marks_file": os.path.relpath(MARKS_FILE, TPF_ROOT), "marks_sha256": sha_marks,
            "n_runs": len(marks), "scales": SCALES, "k_list": list(K_LIST),
            "params": {
                "X_price_pct": X_PRICE * 100, "X_time_h": X_TIME_H,
                "x_pre_fixed": "JA — WP-012 §2/§3, 2026-11-14, VOR Markierung und VOR jeder Auswertung",
                "direction_enforced": "up→Auto-Hoch, down→Auto-Tief",
                "mitte": "GESTRIChEN (Review: keine Aussagekraft für Wendepunkt)",
                "controls": "verschobene Enden ±U(1..30 d) + zufällige Zeitpunkte, B=1000/Zeile, gleiche Kriterien",
                "wilson": "95 % für alle Raten",
            },
            "std_ret_sel": {tf: round(sd_map[tf], 6) for tf in SCALES},
            "n_auto_tp_selection": {tf: {str(k): auto[tf][k]["n"] for k in K_LIST} for tf in SCALES},
            "median_auto_leg_h_k3": {tf: auto[tf][ZIGZAG_K]["median_leg_h"] for tf in SCALES},
            "withdrawn_claims_v1": ["3× bestätigt", "1× nicht unterstützt", "Böden werden schlechter getroffen"],
            "scale_finding": "Nutzer-Läufe: Median 14 d / 31 % ≈ 1d-Skala (nicht 1h); Skalen-Entscheidung = OFFEN (Nutzer); "
                             "WP-013 (Phase C) ERST NACH der Entscheidung (Review).",
            "independence_note": "Werkzeug zeigt NUR nackten Kurs (KEINE MAs, KEINE Auto-Wendepunkte, KEIN Extrem-Snap); "
                                 "Klick = nächster Punkt der angezeigten Ansicht (Auflösung = Zoom beim Markieren). "
                                 "Exakte 0/0-Treffer (#10/#13/#14) = Klick auf exakt die Extrem-Bar (sichtbar am nackten Kurs).",
            "determinism": "OK (beobachtet + Kontrollen zweifach identisch)",
        },
        "runs": run_stats["per_run"],
        "run_stats": run_stats,
        "chain": chain,
        "observed": observed,
        "precision": precision,
        "controls": controls,
        "calibration_grid_1d": calib,
        "status_note": "VOLLSTÄNDIGE Markierung (32 Läufe, 2018-03→2024-12): Kalibrierung 2018–21 (#1–#18) "
                       "+ Bestätigung 2021–24 (#19–#32, §8.2 zwei Zoomstufen). Zahlen = deskriptiv + kontrolliert "
                       "(Kontrollen + Wilson-CI). Keine Nachsteuerung der Schwellen durch den Agenten — "
                       "Skalen-Entscheidung bleibt beim Nutzer (§8.1).",
    }
    os.makedirs(OUT, exist_ok=True)
    out_path = os.path.join(OUT, "d38_eval_report_v3.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1, ensure_ascii=False)
    sha = sha256_file(out_path)

    # ---------------- deutsche Zusammenfassung
    print("\n" + "=" * 84)
    print(f"D-38 v3 (BESTÄTIGUNG) — {len(runs)} Läufe (2018-03→2024-12) · Richtung erzwungen · ohne „Mitte\" · "
          f"Kontrollen + Precision + Wilson + relative Abweichungen (LOGIK = v2 unverändert)")
    print("=" * 84)
    print(f"Lauf-Statistik: Amplitude median {run_stats['median_amp_pct']} % (p10–p90: "
          f"{run_stats['amplitude_pct']['p10']}–{run_stats['amplitude_pct']['p90']} %), "
          f"Dauer median {run_stats['median_dur_h']} h ≈ {run_stats['median_dur_h']/24:.1f} d")
    print(f"Kette: {chain['n_distinct_boundaries']} eindeutige Grenzen, {chain['n_chain_breaks']} Brüche → "
          f"{chain['n_chain_breaks']+1} Segmente (unabhängige Information < {len(runs)})")
    print(f"Auto-Bein-Median (k3): " + " · ".join(
        f"{tf} {auto[tf][ZIGZAG_K]['median_leg_h']} h" for tf in SCALES))
    print("\nBeobachtet (ENDE → nächster Auto-WP gleicher Richtung), X = ±1,0 %/±24 h (VORAB FIXIERT):")
    print(f"{'Skala':<5} {'k':<3} {'Treffer':<9} {'Rate [95%CI]':<24} {'Med.Δt [h]':<12} {'Med.Δp [%]':<10} {'Δp rel. Amp. p50':<14}")
    for tf in SCALES:
        for k in K_LIST:
            o = observed[f"{tf}_k{k}"]
            ci = o["wilson95"]
            print(f"{tf:<5} {k:<3} {o['agree_abs_X']}/{o['n']:<6} {o['rate']:<6} [{ci[0]:.3f}..{ci[1]:.3f}]        "
                  f"{o['abs_time_h']['p50']:<12} {o['abs_price_pct']['p50']:<10} {o['rel_of_amp_pct']['p50']:<14}")
    print("\nKontrollen (Zufallsrate, gleiche Kriterien):")
    print(f"{'Skala':<5} {'k':<3} {'verschobene Enden [95%CI]':<30} {'zufällige Zeitpunkte [95%CI]':<30}")
    for tf in SCALES:
        for k in K_LIST:
            c = controls[tf][k]
            s, r_ = c["shifted_ends"], c["random_times"]
            print(f"{tf:<5} {k:<3} {s['rate']:<8} [{s['wilson95'][0]:.3f}..{s['wilson95'][1]:.3f}]          "
                  f"{r_['rate']:<8} [{r_['wilson95'][0]:.3f}..{r_['wilson95'][1]:.3f}]")
    print("\nPrecision je Skala (Auto-WPs im Mark-Span 2018-03→2024-12; Anteil OHNE Nutzer-Markierung):")
    for tf in SCALES:
        for k in K_LIST:
            p = precision[f"{tf}_k{k}"]
            print(f"  {tf} k{k}: {p['n_tp_span']} Auto-WPs, {p['matched_by_user']} mit Markierung → "
                  f"Precision {p['precision']} · OHNE Markierung: {p['share_auto_without_mark']}")
    print("\nKalibrierungs-Grid (1d, NEUTRAL — Auswahl = Nutzer, Bestätigung 2020–24):")
    print(f"  σ_1d = {calib['sigma_1d_pct']} % · Span: {precision['1h_k3']['span']}")
    print(f"  {'τ %':<6} {'τ/σ1d':<7} {'n_WP(sel)':<9} {'n_WP(span)':<10} {'Bein-Med[h]':<11} "
          f"{'Med.Δt[h]':<10} {'Med.Δp[%]':<10} {'in 24h':<7} {'in 1%':<7} {'in X':<6}")
    for g in calib["grid"]:
        print(f"  {g['tau_pct']:<6} {g['tau_over_sigma_1d']:<7} {g['n_tp_selection']:<9} {g['n_tp_in_span']:<10} "
              f"{str(g['median_leg_h']):<11} {str(g['med_d_time_h']):<10} {str(g['med_d_price_pct']):<10} "
              f"{str(g['frac_within_24h']):<7} {str(g['frac_within_1pct']):<7} {str(g['frac_X_abs']):<6}")
    print(f"\nReport: {os.path.relpath(out_path, TPF_ROOT)} (SHA-256 {sha[:12]}…)")
    print('Zurückgenommen (v1): „3× bestätigt", „1× nicht unterstützt", „Böden schlechter". '
          'Skalen-Entscheidung = OFFEN (Nutzer) → WP-013 erst danach.')
    return 0

if __name__ == "__main__":
    sys.exit(main())
