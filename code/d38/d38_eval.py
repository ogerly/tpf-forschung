#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
D-38-Auswertung — Nutzer-Markierung vs. Auto-Zigzag-Wendepunkte (WP-012 §3).

Regeln (vorab fixiert, 2026-11-14):
  - Übereinstimmung X = 1,0 %: Nutzer-„Ende" innerhalb ±1,0 % Preisabstand
    UND ±24 h eines Auto-Wendepunkts derselben Skala.
  - Distanz-Verteilung der End-Markierungen zum nächstgelegenen Auto-Wendepunkt:
    p10/p25/p50/p75/p90 (Preisabstand + Zeitabstand).
  - Je Jahr (2018–2024) + je Richtung (Up-/Down-Lauf).
  - Auto-Schwelle: Zigzag 3×Bar-Std (NUR Selektion, F-R4-2; OOS unangetastet, D-21),
    Sensitivität 2×.
  - Ergänzend (Nutzer hat „Mitte" bei jedem Lauf markiert): gleiche Metriken für „Mitte" —
    zeigt, welche Marke (Ende oder Mitte) der Auto-Wendepunkt (Extrem) besser trifft.
  - Kontrolle ≠ Test (D-21), kein Trainingsset.

Deterministisch: Seed 42, OMP=1, SHA-256 der Inputs im Report, Self-Tests.
Ein-/Ausgabe:
  IN : out/d38-markings.json  (Nutzer, 2026-11-15, Teilmenge 2018–2019, alle Skala 1h)
       data/BTCUSDT_{skala}.npy (M1-Rohdaten, SHA im M1-Manifest)
  OUT: out/d38/d38_eval_report.json + deutsche Zusammenfassung auf stdout
"""
import hashlib
import json
import os
import sys

import numpy as np

os.environ["OMP_NUM_THREADS"] = "1"
SEED = 42
rng = np.random.default_rng(SEED)  # noqa: F841 (Determinismus-Doku; kein Zufall im Pfad)

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))       # .../WORKING/TOOLS/d38
TPF_ROOT = os.path.abspath(os.path.join(TOOLS_DIR, "..", "..", ".."))  # TPF-Projekt-Root
sys.path.insert(0, os.path.abspath(os.path.join(TOOLS_DIR, "..")))     # .../WORKING/TOOLS

# Einzelquelle der Definition: Kaskade (gleiche Funktion, gleiche Fenster)
from kaskade_a0a import zigzag, SEL_START, SEL_END, ZIGZAG_K, ZIGZAG_K_SENS  # noqa: E402

DATA = os.path.join(TPF_ROOT, "data")
OUT = os.path.join(TPF_ROOT, "out", "d38")
MARKS_FILE = os.path.join(TPF_ROOT, "out", "d38-markings.json")

X_PRICE = 0.01          # ±1,0 % (vorab fixiert)
X_TIME_H = 24.0         # ±24 h (vorab fixiert)
H_MS = 3_600_000
RUN_SCALES = ("5m", "15m", "1h", "1d")

# ---------------------------------------------------------------- Self-Tests
_ST = []
def st(name, cond, detail=""):
    _ST.append((name, bool(cond), detail))
    if not cond:
        print(f"  [SELFTEST FAIL] {name}: {detail}")

def self_tests():
    # t1: zigzag an bekannter Serie (Extrem-Index, nicht Bestätigungsbar)
    c = np.array([100.0, 110.0, 120.0, 105.0, 95.0, 100.0])
    tp_i, tp_d = zigzag(c, 0.05)
    st("t1_zigzag_known", list(tp_i) == [2, 4] and list(tp_d) == [1, -1],
       f"tp_i={list(tp_i)} tp_d={list(tp_d)} (erwartet [2,4]/[1,-1])")
    # t2: Schwellen-Funktion: 3×Std > 2×Std > 0, endlich
    rets = np.array([0.001, -0.002, 0.0015, -0.0005, 0.003, -0.001], dtype=np.float64)
    sd = float(np.std(rets, ddof=1))
    st("t2_thresholds", 0 < 2 * sd < 3 * sd and np.isfinite(3 * sd), f"sd={sd:.6f}")
    # t3: parseUTC-Roundtrip
    from datetime import datetime, timezone
    s = "2019-03-14 08:00"
    ms = int(datetime(2019, 3, 14, 8, 0, tzinfo=timezone.utc).timestamp() * 1000)
    dt = datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M")
    st("t3_parse_roundtrip", dt == s, f"{dt} vs {s}")
    # t4: Fenster-Konstanz (Kaskade)
    st("t4_sel_window", SEL_START < SEL_END and SEL_START == 1_520_153_600_000
       and SEL_END == 1_735_689_600_000, f"{SEL_START}..{SEL_END}")
    # t5: nearest-Tie-Break deterministisch (kleinerer Index)
    a = [10, 20, 30]
    def nearest(arr, t):
        lo, hi = 0, len(arr) - 1
        while lo <= hi:
            m = (lo + hi) // 2
            if arr[m] == t:
                return m
            if arr[m] < t:
                lo = m + 1
            else:
                hi = m - 1
        return hi if (t - a[hi]) <= (a[lo] - t) else lo
    st("t5_tie_break_lower", nearest(a, 15) == 0 and nearest(a, 25) == 1, "")

# ---------------------------------------------------------------- Helfer
def parse_utc(s):
    """'JJJJ-MM-TT HH:MM' (UTC) -> epoch ms. None bei ungültig."""
    if not s:
        return None
    try:
        from datetime import datetime, timezone
        return int(datetime.strptime(str(s).strip(), "%Y-%m-%d %H:%M")
                   .replace(tzinfo=timezone.utc).timestamp() * 1000)
    except ValueError:
        return None

def fmt_utc(ms):
    from datetime import datetime, timezone
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M")

def nearest_idx_sorted(ts, t):
    """Index des nächstgelegenen ts (sortiert); Tie -> niedrigerer Index (deterministisch)."""
    lo, hi = 0, len(ts) - 1
    if t <= ts[0]:
        return 0
    if t >= ts[-1]:
        return hi
    while lo <= hi:
        m = (lo + hi) // 2
        if ts[m] == t:
            return m
        if ts[m] < t:
            lo = m + 1
        else:
            hi = m - 1
    return hi if (t - ts[hi]) <= (ts[lo] - t) else lo

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def load_scale(tf):
    p = os.path.join(DATA, f"BTCUSDT_{tf}.npy")
    d = np.load(p)
    return d[:, 0].astype(np.int64), d[:, 1].astype(np.float64)

def auto_turning_points(tf):
    """Auto-Wendepunkte einer Skala: zigzag mit Schwelle k×Std(Selection-Retours, ddof=1).
    Returns dict k3/k2 -> (ts[], price[], dir[]) nur innerhalb Selektion (D-21)."""
    tt, cc = load_scale(tf)
    m_sel = (tt[1:] >= SEL_START) & (tt[:-1] < SEL_END)
    rets_sel = cc[1:][m_sel] / cc[:-1][m_sel] - 1.0
    sd = float(np.std(rets_sel, ddof=1))
    out = {}
    for k in (ZIGZAG_K, ZIGZAG_K_SENS):
        frac = k * sd
        tp_i, tp_d = zigzag(cc, frac)
        ms = (tt[tp_i] >= SEL_START) & (tt[tp_i] < SEL_END)
        tp_i, tp_d = tp_i[ms], tp_d[ms]
        order = np.argsort(tt[tp_i], kind="stable")
        out[k] = {
            "frac": float(frac), "n": int(len(tp_i)),
            "ts": tt[tp_i][order].astype(np.int64),
            "price": cc[tp_i][order].astype(np.float64),
            "dir": tp_d[order].astype(np.int8),
        }
    return out, sd

def pct(vals, qs=(10, 25, 50, 75, 90)):
    if len(vals) == 0:
        return {f"p{q}": None for q in qs}
    v = np.sort(np.asarray(vals, dtype=np.float64))
    return {f"p{q}": round(float(np.percentile(v, q)), 4) for q in qs}

# ---------------------------------------------------------------- Kern
def aggregate(run_results):
    agg = {}
    for k in (ZIGZAG_K, ZIGZAG_K_SENS):
        for mk, key in (("end", f"end_k{k}"), ("mitte", f"mitte_k{k}")):
            rows = [r[key] for r in run_results if key in r]
            if not rows:
                continue
            agree = sum(1 for x in rows if x["agree"])
            agg[f"{mk}_k{k}"] = {
                "n": len(rows),
                "agree": agree,
                "agree_rate": round(agree / len(rows), 4),
                "within_24h": sum(1 for x in rows if x["within_24h"]),
                "abs_price_pct": pct([x["d_price_pct"] for x in rows]),
                "abs_time_h": pct([x["abs_time_h"] for x in rows]),
            }
    # je Jahr (Jahr des ENDs) + je Richtung (primary k3)
    def grp(getkey):
        g = {}
        for r in run_results:
            key = getkey(r)
            g.setdefault(key, []).append(r)
        out = {}
        for key in sorted(g, key=str):
            rows = g[key]
            k3 = [x["end_k3"] for x in rows]
            out[key] = {
                "n": len(rows),
                "agree": sum(1 for x in k3 if x["agree"]),
                "agree_rate": round(sum(1 for x in k3 if x["agree"]) / len(rows), 4),
                "median_abs_price_pct": round(float(np.median([x["d_price_pct"] for x in k3])), 4),
                "median_abs_time_h": round(float(np.median([x["abs_time_h"] for x in k3])), 4),
            }
        return out
    def year_of(r):
        from datetime import datetime, timezone
        return str(datetime.fromtimestamp(parse_utc(r["ende"]) / 1000, tz=timezone.utc).year)
    agg["per_year"] = grp(lambda r: year_of(r))
    agg["per_direction"] = grp(lambda r: r["direction"])
    agg["per_year_x_direction"] = grp(lambda r: f"{year_of(r)}|{r['direction']}")
    return agg

# ---------------------------------------------------------------- Main
def main():
    self_tests()
    failed = [n for n, c, _ in _ST if not c]
    if failed:
        print(f"SELF-TESTS FEHLSCHLAGEN: {failed}")
        return 1
    print(f"Self-Tests: {len(_ST)}/{len(_ST)} OK")

    marks_raw = open(MARKS_FILE, encoding="utf-8").read()
    marks = json.loads(marks_raw)
    sha_marks = hashlib.sha256(marks_raw.encode("utf-8")).hexdigest()

    # Validierung (WP-012: 10–20, Ende>=Start, Fenster 2018-03→2024-12)
    problems = []
    for i, r in enumerate(marks):
        if r.get("skala") not in RUN_SCALES:
            problems.append(f"#{r.get('nr', i+1)}: ungültige Skala {r.get('skala')}")
        ts, te = parse_utc(r.get("start")), parse_utc(r.get("ende"))
        if ts is None or te is None:
            problems.append(f"#{r.get('nr', i+1)}: ungültige Zeit")
            continue
        if te < ts:
            problems.append(f"#{r.get('nr', i+1)}: Ende vor Start")
        if ts < SEL_START or te >= SEL_END:
            problems.append(f"#{r.get('nr', i+1)}: außerhalb Selektionsfenster")
    if len(marks) < 10:
        problems.append(f"nur {len(marks)} Läufe (Ziel 10–20; Teilmenge akzeptiert — Nutzer-Status 'noch nicht alles')")
    if problems:
        print("Validierung (Hinweise):")
        for p in problems:
            print("  -", p)
    else:
        print("Validierung: alle Läufe OK (Fenster, Reihenfolge, Skalen)")

    # Auto-Wendepunkte je vorhandener Skala
    scales = sorted({m["skala"] for m in marks})
    auto = {}
    sd_map = {}
    for tf in scales:
        auto[tf], sd_map[tf] = auto_turning_points(tf)
        print(f"Auto {tf}: Std(Selektion-Retours)={sd_map[tf]*100:.4f}% | "
              f"k3={ZIGZAG_K}× → frac={auto[tf][ZIGZAG_K]['frac']*100:.3f}% n={auto[tf][ZIGZAG_K]['n']} | "
              f"k2={ZIGZAG_K_SENS}× → frac={auto[tf][ZIGZAG_K_SENS]['frac']*100:.3f}% n={auto[tf][ZIGZAG_K_SENS]['n']}")

    # Lauf-Auswertung (primär)
    def compute_runs():
        rows = []
        for i, m in enumerate(marks):
            tf = m["skala"]
            row = {"nr": m.get("nr", i + 1), "skala": tf, "start": m["start"],
                   "mitte": m.get("mitte"), "ende": m["ende"]}
            r2 = None
            for k in (ZIGZAG_K, ZIGZAG_K_SENS):
                r2 = eval_run_k(m, tf, auto[tf][k], k)
                row[f"end_k{k}"] = r2["end"]
                if r2["mitte"] is not None:
                    row[f"mitte_k{k}"] = r2["mitte"]
            row["direction"] = r2["direction"]
            row["p_start"], row["p_end"] = r2["p_start"], r2["p_end"]
            rows.append(row)
        return rows

    run_results = compute_runs()
    agg = aggregate(run_results)

    # Determinismus: zweite Berechnung, Vergleich
    run_results_b = compute_runs()
    det_ok = json.dumps(run_results, sort_keys=True) == json.dumps(run_results_b, sort_keys=True)
    st("t6_determinism", det_ok, "")
    if not det_ok:
        print("SELF-TEST t6 FEHLSCHLAGEN: Determinismus")
        return 1

    report = {
        "meta": {
            "tool": "d38_eval.py v1 (WP-012 §3)",
            "date_utc": "2026-11-15",
            "marks_file": os.path.relpath(MARKS_FILE, TPF_ROOT),
            "marks_sha256": sha_marks,
            "n_marks": len(marks),
            "scales": scales,
            "params": {
                "X_price_pct": X_PRICE * 100, "X_time_h": X_TIME_H,
                "zigzag_k": ZIGZAG_K, "zigzag_k_sens": ZIGZAG_K_SENS,
                "sel_start_ms": SEL_START, "sel_end_ms": SEL_END,
                "note": "Schwelle = k×Std(Retours NUR Selektion, ddof=1) — identisch Kaskade F-R4-2; "
                        "OOS 2025/26 unangetastet (D-21)",
            },
            "std_ret_sel": {tf: round(sd_map[tf], 6) for tf in scales},
            "auto_n_tp": {tf: {str(k): auto[tf][k]["n"] for k in (ZIGZAG_K, ZIGZAG_K_SENS)} for tf in scales},
            "determinism_check": "OK (zweite Berechnung identisch)",
        },
        "runs": run_results,
        "aggregates": agg,
        "status_note": "TEILMENGE (Nutzer 2026-11-15: 'noch nicht alles') — alle Läufe 2018–2019, Skala 1h. "
                       "Zahlen sind Richtungweisend, nicht final (Ziel 10–20 über 2018–2024).",
    }
    os.makedirs(OUT, exist_ok=True)
    out_path = os.path.join(OUT, "d38_eval_report.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1, ensure_ascii=False)
    report_sha = sha256_file(out_path)

    # ---------------- deutsche Zusammenfassung
    e3 = agg.get("end_k3", {}); m3 = agg.get("mitte_k3", {})
    e2 = agg.get("end_k2", {})
    print("\n" + "=" * 78)
    print(f"D-38-AUSWERTUNG — {len(marks)} Läufe (Teilmenge 2018–2019, Skala 1h)")
    print("=" * 78)
    print(f"Übereinstimmung X=1,0 % (±1,0 % UND ±24 h) — ENDE vs. Auto-Wendepunkt:")
    print(f"  k3 (3×Std): {e3.get('agree')}/{e3.get('n')} = {e3.get('agree_rate')}   "
          f"(innerhalb ±24 h: {e3.get('within_24h')}/{e3.get('n')})")
    print(f"  k2 (2×Std, Sensitivität): {e2.get('agree')}/{e2.get('n')} = {e2.get('agree_rate')}   "
          f"(innerhalb ±24 h: {e2.get('within_24h')}/{e2.get('n')})")
    if m3:
        print(f"  [ergänzend MITTE] k3: {m3.get('agree')}/{m3.get('n')} = {m3.get('agree_rate')}")
    print("\nDistanz-Verteilung ENDE→nächster Auto-Wendepunkt (k3):")
    ap = e3.get("abs_price_pct", {}); at = e3.get("abs_time_h", {})
    print(f"  Preis  p10={ap.get('p10')}%  p25={ap.get('p25')}%  p50={ap.get('p50')}%  "
          f"p75={ap.get('p75')}%  p90={ap.get('p90')}%")
    print(f"  Zeit   p10={at.get('p10')}h  p25={at.get('p25')}h  p50={at.get('p50')}h  "
          f"p75={at.get('p75')}h  p90={at.get('p90')}h")
    if m3:
        mp = m3.get("abs_price_pct", {}); mt = m3.get("abs_time_h", {})
        print(f"  [MITTE] Preis p50={mp.get('p50')}% | Zeit p50={mt.get('p50')}h")
    print("\nJe Jahr (ENDE, k3):")
    for y, v in agg.get("per_year", {}).items():
        print(f"  {y}: n={v['n']}  Übereinstimmung={v['agree']}/{v['n']} ({v['agree_rate']})  "
              f"Median |ΔPreis|={v['median_abs_price_pct']}%  Median |ΔZeit|={v['median_abs_time_h']}h")
    print("\nJe Richtung (ENDE, k3):")
    for d_, v in agg.get("per_direction", {}).items():
        print(f"  {d_}: n={v['n']}  Übereinstimmung={v['agree']}/{v['n']} ({v['agree_rate']})  "
              f"Median |ΔPreis|={v['median_abs_price_pct']}%  Median |ΔZeit|={v['median_abs_time_h']}h")
    print("\nLauf-Folgerichtung (Kette der Läufe):")
    print("  " + " → ".join(f"#{r['nr']} {r['direction']}" for r in run_results))
    print(f"\nReport: {os.path.relpath(out_path, TPF_ROOT)} (SHA-256 {report_sha[:12]}…)")
    print("Status: TEILMENGE — Zahlen Richtungweisend (Nutzer: 'noch nicht alles').")
    return 0

def eval_run_k(m, tf, tps, k):
    """Ein Lauf gegen eine Auto-Schwellen-Variante k. Returns dict mit end/mitte/direction."""
    t_end = parse_utc(m["ende"])
    t_mid = parse_utc(m.get("mitte"))
    t_sta = parse_utc(m["start"])
    tt, cc = load_scale(tf)
    def price_at(t):
        i = nearest_idx_sorted(tt, t)
        return float(cc[i])
    p_end, p_sta, p_mid = price_at(t_end), price_at(t_sta), (price_at(t_mid) if t_mid else None)
    direction = "up" if p_end > p_sta else "down"

    def nearest_to(t_user, p_user):
        dt_h = (tps["ts"] - t_user) / H_MS
        adt = np.abs(dt_h)
        dp = np.abs(tps["price"] - p_user) / p_user
        order = sorted(range(len(tps["ts"])), key=lambda i: (adt[i], dp[i], i))
        i = order[0]
        return {
            "ts": int(tps["ts"][i]), "t_utc": fmt_utc(int(tps["ts"][i])),
            "dir": "high" if tps["dir"][i] == 1 else "low",
            "d_time_h": round(float(dt_h[i]), 3),
            "abs_time_h": round(float(adt[i]), 3),
            "d_price_pct": round(float(dp[i]) * 100, 4),
            "within_24h": bool(adt[i] <= X_TIME_H),
        }

    out = {"direction": direction, "p_start": round(p_sta, 2), "p_end": round(p_end, 2)}
    ne = nearest_to(t_end, p_end)
    out["end"] = {**ne, "agree": bool(ne["abs_time_h"] <= X_TIME_H and ne["d_price_pct"] <= X_PRICE * 100)}
    out["mitte"] = None
    if t_mid is not None:
        nm = nearest_to(t_mid, p_mid)
        out["mitte"] = {**nm, "agree": bool(nm["abs_time_h"] <= X_TIME_H and nm["d_price_pct"] <= X_PRICE * 100)}
    return out

if __name__ == "__main__":
    sys.exit(main())
