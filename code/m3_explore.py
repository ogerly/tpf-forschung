#!/usr/bin/env python3
"""M3 Phase 1 — Explorative Analyse (TPF/WH-001 §5 M3; Nutzer-Strategie „15m-Start, Abstieg in 1m/5m").

Nur numpy. Eingaben: data/BTCUSDT_1m.npy (Kerzen), out/m2/tf_features/<tf>.npy + times (M2-Outputs).
Keine Data-Leakage (I-1): Features je Zeile = Zustand ABGESCHLOSSENER Kerzen (M2-Alignierung);
Forward-Returns werden getrennt aus dem Kurs berechnet und NUR für die Auswertung genutzt.
Ab Moment $t$: Referenzkurs = Close der letzten 1m-Kerze mit Open ≤ t−1m (abgeschlossen um t).

Analysen:
  A · Multi-TF-Alignment (Trend-Bild WH-001 §2): Regime-Verteilung (15m), Cross-TF-Korrelation
    d_k (1m vs. 15m), d20-Konsens (1m+5m+15m) vs. Forward-Return 24 h.
  B · C(t) vor großen Ausbrüchen: Ausbruch = +5 % innerhalb 72 h (1h-Gitter);
    Perzentile von C/d_k (15m, 1h, 1d) im Ausbruch-Moment, t−24 h, t−48 h vs. Basis;
    Anteil mit C(15m) unter Basis-Quartilen (Verdichtung vor Bewegung).
  C · Hypothesen-Test „50/100-Nachziehen vs. Fehlausbruch" (Nutzer-Hypothese aus v5):
    15m/1h/1d — d20-Kreuzung ↑; Follow = d50 & d100 nach N Bars > 0; Failure = d20 kehrt binnen N zurück;
    Outcome = Forward-Return 72 h; Gruppen-Vergleich (Median + Welch-t, Normal-Näherung).
  D · k-NN-Erstprobe (M4-Vorläufer): aktueller 15m-Zustand → Top-10 ähnliche historische Zustände
    (z-normierter 43-d 15m-Raum, Kandidaten ≥ 24 h entfernt, ohne 72-h-Outcome) + deren Forward-Pfade.

Report: out/m3/m3_explore_report.json. Deterministisch.
"""
from __future__ import annotations

import json
import math
import time as _time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DT = {"1m": 60_000, "5m": 300_000, "15m": 900_000, "30m": 1_800_000, "1h": 3_600_000,
      "4h": 14_400_000, "6h": 21_600_000, "12h": 43_200_000, "1d": 86_400_000}
N_BASE = 43
ONE_M = 60_000


def iso(ms: int) -> str:
    return _time.strftime("%Y-%m-%dT%H:%M:%SZ", _time.gmtime(ms / 1000))


def load_tf(tf: str) -> tuple[np.ndarray, np.ndarray, dict]:
    T = np.load(ROOT / "out" / "m2" / "tf_features" / f"{tf}_times.npy").astype(np.int64)
    F = np.load(ROOT / "out" / "m2" / "tf_features" / f"{tf}.npy").astype(np.float64)
    names = json.loads((ROOT / "out" / "m2" / "column_names.json").read_text())
    base = [b.split(".", 1)[1] for b in names[1:1 + N_BASE]]   # „1m.d5“ → „d5“ (Block-Reihenfolge)
    return T, F, {b: i for i, b in enumerate(base)}


def pct(x: np.ndarray, q: float) -> float:
    return float(np.percentile(x, q))


def welch_t(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    na, nb = a.size, b.size
    va, vb = a.var(ddof=1), b.var(ddof=1)
    se = np.sqrt(va / na + vb / nb)
    if se == 0:
        return 0.0, 1.0
    t = (a.mean() - b.mean()) / se
    p = float(2 * (1 - 0.5 * (1 + math.erf(float(abs(t)) / math.sqrt(2)))))   # Normal-Näherung (df groß)
    return float(t), min(1.0, p)


def last_completed_1m(t1m: np.ndarray, t_mom: np.ndarray) -> np.ndarray:
    """Index der letzten 1m-Kerze, die um Moment t abgeschlossen ist (Open ≤ t−1m)."""
    return np.searchsorted(t1m, t_mom - ONE_M, side="right") - 1


def main() -> None:
    t0 = _time.time()
    a = np.load(ROOT / "data" / "BTCUSDT_1m.npy")
    t1m, c1m = a[:, 0].astype(np.int64), a[:, 1].astype(np.float64)

    T1, F1, I1 = load_tf("1m")
    T5, F5, I5 = load_tf("5m")
    T15, F15, I15 = load_tf("15m")
    T1H, F1H, I1H = load_tf("1h")
    T1D, F1D, I1D = load_tf("1d")

    rep: dict = {"phase": "M3-1 Explorative Analyse",
                 "generated_utc": iso(int(_time.time() * 1000)),
                 "spec": "WH-001 v1.3 §5 M3",
                 "input": {"features": "out/m2/tf_features (M2-FAZIT, Matrix-SHA 7cf5be38…)",
                           "candles": "data/BTCUSDT_1m.npy (M1-Manifest unverändert)"}}

    def r_from(t_mom: np.ndarray, bars_1m: int) -> np.ndarray:
        iF = last_completed_1m(t1m, t_mom)
        ok = (iF >= 0) & (iF + bars_1m < c1m.size)
        out = np.full(t_mom.size, np.nan)
        out[ok] = c1m[iF[ok] + bars_1m] / c1m[iF[ok]] - 1.0
        return out

    # ---------------- A · Multi-TF-Alignment ----------------
    mom = T15 + DT["15m"]                                  # Moment = 15m-Kerzenschluss
    i1 = np.searchsorted(T1, mom - ONE_M, side="right") - 1   # letzte 1m-Kerze, abgeschlossen um mom
    i5 = np.searchsorted(T5, mom - DT["5m"], side="right") - 1
    sel = np.where((i1 >= 0) & (i5 >= 0) & (i1 < F1.shape[0]) & (i5 < F5.shape[0]))[0]

    A: dict = {"n_aligned_rows": int(sel.size)}
    # Regime (15m): Vorzeichen (d5, d20, d50, d100)
    bits = (np.sign(F15[sel, I15["d5"]]) > 0) + 2 * (np.sign(F15[sel, I15["d20"]]) > 0) \
        + 4 * (np.sign(F15[sel, I15["d50"]]) > 0) + 8 * (np.sign(F15[sel, I15["d100"]]) > 0)
    counts = np.bincount(bits, minlength=16)
    A["regime_15m_d5_d20_d50_d100"] = {
        f"{'+-'[j & 1]} {'+-'[(j >> 1) & 1]} {'+-'[(j >> 2) & 1]} {'+-'[(j >> 3) & 1]}": int(c)
        for j, c in enumerate(counts) if c
    }
    # Cross-TF-Korrelation d_k (1m vs. 15m, gleiche Momente)
    A["corr_1m_vs_15m"] = {
        f"d{k}": float(np.corrcoef(F1[i1[sel], I1[f"d{k}"]], F15[sel, I15[f"d{k}"]])[0, 1])
        for k in (5, 20, 50, 100)
    }
    # d20-Konsens (Anzahl von {1m,5m,15m} mit d20>0) vs. Forward-Return 24 h
    cons = ((F1[i1[sel], I1["d20"]] > 0).astype(int)
            + (F5[i5[sel], I5["d20"]] > 0).astype(int)
            + (F15[sel, I15["d20"]] > 0).astype(int))
    r24 = r_from(mom[sel], 1440)
    A["consensus_d20_vs_r24h"] = {}
    for lvl in range(4):
        m_ = (cons == lvl) & ~np.isnan(r24)
        if m_.sum() < 30:
            continue
        A["consensus_d20_vs_r24h"][f"{lvl}/3 TFs mit d20>0"] = {
            "n": int(m_.sum()), "mean": float(r24[m_].mean()), "median": float(np.median(r24[m_]))}
    rep["A"] = A

    # ---------------- B · C(t) vor großen Ausbrüchen ----------------
    def tf_series(dt: int) -> tuple[np.ndarray, np.ndarray]:
        b = (t1m // dt) * dt
        order = np.argsort(b, kind="stable")
        bs, cs = b[order], c1m[order]
        ub = np.unique(bs)
        li = np.searchsorted(bs, ub, side="right") - 1
        T, C = ub, cs[li]
        keep = (T + dt) <= (int(t1m[-1]) + ONE_M)
        return T[keep], C[keep]

    TH, CH = tf_series(DT["1h"])
    H = 72
    nH = CH.size
    win = np.lib.stride_tricks.sliding_window_view(CH, H + 1)
    maxf = win.max(axis=1) / win[:, 0] - 1.0
    minf = win.min(axis=1) / win[:, 0] - 1.0
    brk = np.where(maxf >= 0.05)[0]

    TFSETS = {"15m": (T15, F15, I15), "1h": (T1H, F1H, I1H), "1d": (T1D, F1D, I1D)}
    base = {}
    for tf, (T, F, IX) in TFSETS.items():
        for key in ("C", "d5", "d20", "d50", "d100"):
            base[f"{tf}.{key}"] = (pct(F[:, IX[key]], 25), pct(F[:, IX[key]], 50), pct(F[:, IX[key]], 75))

    def feat_at(tf: str, key: str, t_mom: np.ndarray) -> np.ndarray:
        T, F, IX = TFSETS[tf]
        i = np.searchsorted(T, t_mom - DT[tf], side="right") - 1
        good = (i >= 0) & (i < F.shape[0])
        out = np.full(t_mom.size, np.nan)
        out[good] = F[i[good], IX[key]]
        return out

    B: dict = {"definition": "Ausbruch: max(+5 %) innerhalb 72 h (1h-Gitter)",
               "n_breakouts": int(brk.size),
               "n_clean_min_gt_2pct": int((minf[brk] > -0.02).sum()),
               "breakout_rate": float(brk.size / (nH - H))}
    for off_h, label in ((0, "moment"), (24, "t-24h"), (48, "t-48h")):
        t_mom = (TH[brk] + DT["1h"]) - off_h * 3_600_000
        row = {}
        for tf in ("15m", "1h", "1d"):
            for key in ("C", "d5", "d20", "d50", "d100"):
                vals = feat_at(tf, key, t_mom)
                vals = vals[~np.isnan(vals)]
                if vals.size < 10:
                    continue
                row[f"{tf}.{key}"] = {
                    "p25": pct(vals, 25), "p50": pct(vals, 50), "p75": pct(vals, 75),
                    "base_p25": float(base[f"{tf}.{key}"][0]),
                    "base_p50": float(base[f"{tf}.{key}"][1]),
                    "base_p75": float(base[f"{tf}.{key}"][2]),
                }
        B[label] = row
    c15 = feat_at("15m", "C", TH[brk] + DT["15m"])
    c15 = c15[~np.isnan(c15)]
    if c15.size:
        B["compression_before"] = {
            "share_C15m_below_base_p25": float(np.mean(c15 < base["15m.C"][0])),
            "share_C15m_below_base_p50": float(np.mean(c15 < base["15m.C"][1])),
        }
    rep["B"] = B

    # ---------------- C · 50/100-Nachziehen vs. Fehlausbruch ----------------
    C_res: dict = {}
    for tf, (T, F, IX) in TFSETS.items():
        d20, d50, d100 = F[:, IX["d20"]], F[:, IX["d50"]], F[:, IX["d100"]]
        n = F.shape[0]
        Nwin = {"15m": 24, "1h": 12, "1d": 5}[tf]            # Nachzieh-Fenster (6 h / 12 h / 5 d)
        cross = (d20 > 0) & (np.roll(d20, 1) <= 0)
        cross[0] = False
        ev = np.where(cross & (np.arange(n) + Nwin < n))[0]
        d20win = np.lib.stride_tricks.sliding_window_view(d20, Nwin + 1)[ev]
        failure = d20win[:, 1:].min(axis=1) <= 0
        follow = (~failure) & (d50[ev + Nwin] > 0) & (d100[ev + Nwin] > 0)
        mixed = ~(failure | follow)
        r = r_from(T[ev] + DT[tf], 1440)                       # Forward-Return 72 h
        g = {}
        for name, m_ in (("follow", follow), ("failure", failure), ("mixed", mixed)):
            m_ = m_ & ~np.isnan(r)
            g[name] = {"n": int(m_.sum()),
                       **({} if m_.sum() < 20 else
                          {"mean_r72h": float(r[m_].mean()), "median_r72h": float(np.median(r[m_]))})}
        mf = follow & ~np.isnan(r)
        mfa = failure & ~np.isnan(r)
        if mf.sum() >= 20 and mfa.sum() >= 20:
            tstat, pval = welch_t(r[mf], r[mfa])
        else:
            tstat, pval = float("nan"), float("nan")
        entry = {"events": int(ev.size), "groups": g,
                 "welch_follow_minus_failure_r72h": {"t": tstat, "p": pval}}
        if ev.size < 50:
            entry["note"] = "kleine Stichprobe — Richtwert, keine Signifikanz"
        C_res[tf] = entry
    rep["C"] = C_res

    # ---------------- D · k-NN-Erstprobe (15m-Raum) ----------------
    mu, sd = F15.mean(axis=0), F15.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (F15 - mu) / sd
    last, t_last = Z[-1], int(T15[-1])
    cand = (np.abs(T15 - t_last) >= 24 * 3_600_000)
    cand[-(72 * 60 // 15) - 1:] = False                        # ohne 72-h-Outcome-Fenster
    cidx = np.where(cand)[0]
    dist = np.sqrt(((Z[cidx] - last) ** 2).sum(axis=1))
    order = np.argsort(dist)
    # Dedup: ≥ 24 h Abstand zwischen gewählten Kandidaten (keine Episode doppelt)
    MIN_GAP = 24 * 3_600_000
    chosen: list[int] = []
    for o in order:
        if len(chosen) >= 10:
            break
        if all(abs(int(T15[cidx[o]]) - int(T15[cidx[c]])) >= MIN_GAP for c in chosen):
            chosen.append(o)
    top = cidx[np.array(chosen)]
    order = np.array(chosen)
    r24 = r_from(T15[top] + DT["15m"], 1440)
    r72 = r_from(T15[top] + DT["15m"], 10080)
    rep["D"] = {"current_state": {"time": iso(t_last),
                                  "C15m": float(F15[-1, I15["C"]]),
                                  "d20_15m": float(F15[-1, I15["d20"]])},
                "top10": [
                    {"time": iso(int(T15[j])), "dist": float(dist[order[k]]),
                     "r24h": None if np.isnan(r24[k]) else float(r24[k]),
                     "r72h": None if np.isnan(r72[k]) else float(r72[k])}
                    for k, j in enumerate(top)
                ],
                "note": "Erstprobe im 43-d 15m-Raum (z-normiert, Kandidaten ≥ 24 h voneinander entfernt); M4 = k-NN im vollen S_total-Raum (387 d) + Top-10-Fortgang + Episode-Dedup"}

    rep["elapsed_s"] = round(_time.time() - t0, 1)
    out = ROOT / "out" / "m3"
    out.mkdir(exist_ok=True)
    (out / "m3_explore_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False))

    # Konsole: kompakte Zusammenfassung
    print(f"M3-1 Explorative Analyse ({rep['elapsed_s']} s)")
    print(f"A · {A['n_aligned_rows']:,} alignede Momente; Regime (15m d5,d20,d50,d100): {A['regime_15m_d5_d20_d50_d100']}")
    print(f"A · Korrelation 1m↔15m: {A['corr_1m_vs_15m']}")
    print(f"A · d20-Konsens vs. r24h: {A['consensus_d20_vs_r24h']}")
    print(f"B · {B['n_breakouts']:,} Ausbrüche (+5 %/72 h, Rate {B['breakout_rate']:.4f}); clean: {B['n_clean_min_gt_2pct']:,}")
    print(f"B · Verdichtung: {B.get('compression_before')}")
    for tf, c in C_res.items():
        print(f"C · {tf}: {c['events']:,} Kreuzungen; follow {c['groups']['follow']['n']} (Med. {c['groups']['follow'].get('median_r72h','–')}), "
              f"failure {c['groups']['failure']['n']} (Med. {c['groups']['failure'].get('median_r72h','–')}), "
              f"mixed {c['groups']['mixed']['n']}; Welch t={c['welch_follow_minus_failure_r72h']['t']}, p={c['welch_follow_minus_failure_r72h']['p']}")
    print(f"D · aktueller Zustand {rep['D']['current_state']['time']} (C15m={rep['D']['current_state']['C15m']:.3f}); "
          f"Top-10 r72h: {[None if x is None else round(x, 4) for x in [d['r72h'] for d in rep['D']['top10']]]}")
    print(f"Report: {out / 'm3_explore_report.json'}")


if __name__ == "__main__":
    main()
