#!/usr/bin/env python3
# m4_purged_cv.py — D-43 Purged-CV + D-41a Lernkurve + D-44a Shift-Absorption (M4-Erstmodell m4-v1.0)
#
# REGISTRIERUNG VOR LAUF (2026-11-28, WP-037 §15) — nachgeholt aus WP-024 §4:
# D-41a/D-44a/D-43 standen im Trainings-Design, wurden aber NIE ausgeführt (Audit-Fund
# WP-037 §12: kein CV-Report in out/m4_model/). Dieser Lauf holt sie nach — NUR im
# Selektionsfenster (D-21: OOS 2025/26 ist verbraucht; hier wird KEIN OOS berührt).
# Anlass: externe Replikation Rolf Hafner (Runde 2) — auf Trainingszeilen erreichen auch
# zeitlich VERSCHOBENE Features ~60 % Gewinn → Purged-CV mit Embargo = entscheidender Test.
#
# PRÄREGISTRIERUNG (fixiert vor dem Lauf; keine Anpassung nach Sicht auf Ergebnisse):
#   Zellen      : NUR Primärzellen k3 × p50 × {amp, dur} auf 12h (Claim-Punkt WP-014 §2).
#   Datenbasis  : identischer Codepfad wie Phase D kanonisch (import phase_d_modeling —
#                 KEINE Formel-Kopie, Null-Formel-Drift ausgeschlossen; P-1 read-only).
#   Folds       : K = 5 zeitliche Kontiguierblöcke über die Selektionszeilen (chronologisch).
#   PURGE       : Bein-Leakage — kein Bein (leg_id) darf in Train UND Test liegen; Train-
#                 Zeilen mit leg_id ∈ legs(Test-Fold) werden entfernt (Label = Restweg/Restdauer
#                 BIS ZUM BEIN-ENDE → Zeilen desselben Beins teilen Zukunft).
#   EMBARGO     : D-43 registrierte Regel — Gap = max(mediane Beindauer 12h k3, 15 Tage),
#                 zeitbasiert (robust gegen Raster-Lücken), beidseitig je Fold-Grenze.
#   Modelle     : exakt pdm.make_model (HGBR quantile, HGBR_KW fixiert, Seed 42, OMP=1);
#                 M1 = 391 Features · M0 = kausale 4 (D-53). JE Fold-Modell genau 1 Fit.
#   Metrik      : Pinball (q50) je Fold → Mittel; RELATIVER GAIN = (pin_M0 − pin_M1)/pin_M0
#                 + absolut. Hauptfrage: Hält der M1>M0-Kontrast unter Purged-CV?
#   SHIFT-NULL  : Rolfs Prüfung, hier registriert — 20 zeitliche Verschiebungen der M1-
#                 Features gegen Labels (Δ ~ U[30, 180] Tage, Seed 42, zeitreu via
#                 searchsorted — kein Wraparound, Raster-Lücken robust), fixer Split
#                 (Train = Folds 1–4 purged, Test = Fold 5), Zeilen-Subsample 1/5
#                 (deterministisch ::5 — Compute-Budget), M0 bleibt echt (Grundlinie).
#                 p_emp = Anteil Shifts mit Gain ≥ echtem Gain ·
#                 D-44a ABSORPTION: absorbed_frac = Anteil Shifts mit Gain ≥ 0,9 × echter
#                 Gain (registrierte Marge D-44: ≥ 90 % = absorbiert). Ehrlichkeit: kleine
#                 n — empirische Verteilung statt p-Wert-Theater.
#   D-41a       : Lernkurve — Trainingsgrößen {5, 10, 25, 50, 100} % der FRÜHESTEN
#                 Trainingszeilen (Folds 1–4, purged), Eval immer Fold 5 (jüngster Block),
#                 M1+M0 → Gain-Verlauf vs. n.
#   OUT         : out/m4_cv/ (NICHT kanonisch — F-8-Lektion: Self-Tests/Läufe schreiben
#                 nie nach out/phase_d*, out/m4_model* bleibt unangetastet).
#   Selbsttests : t1 Shape/Sortierung/NaN-freie Labels · t2 NUR Selektion (max t < SEL_END)
#                 · t3 Zeit-Embargo ≥ G je Fold-Grenze (beide Segmente) · t4 Bein-Purge
#                 (|legs(train) ∩ legs(test)| = 0) · t5 Pinball-Sanity (perfekt = 0) ·
#                 t6 Shift zeitreu (0 < Δ_min, j[i] < i) · t7 Fold-Grenzen deterministisch.
#   Selbsttest-Fail → Report nur mit error (wie phase_d_modeling.main), Exit 1, KEINE Fits.
#
# Lauf: nice -n 10 WORKING/TOOLS/.venv/bin/python WORKING/TOOLS/m4/m4_purged_cv.py
#       (OMP=1 via pdm-Import; läuft parallel zum v6-G3-Lauf — CPU 1 Kern, kein GPU/LLM-Kontakt)

import gc
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TPF_ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(TPF_ROOT, "WORKING", "TOOLS"))
sys.path.insert(0, os.path.join(TPF_ROOT, "WORKING", "TOOLS", "phase_d"))

import phase_d_modeling as pdm  # noqa: E402  (kanonischer Codepfad — Null-Formel-Drift)

OUT_CV = os.environ.get("M4_CV_OUT", os.path.join(TPF_ROOT, "out", "m4_cv"))
K_FOLDS = 5
N_SHIFTS = 20
SHIFT_DAYS = (30.0, 180.0)
SUBSAMPLE = 5
CURVE_FRACS = (0.05, 0.10, 0.25, 0.50, 1.00)
ABS_MARGIN = 0.90                 # D-44: ≥ 90 % des Gains = absorbiert
EMBARGO_MIN_MS = 15 * 86_400_000  # 15 Tage (D-43-Regel: max(mediane Beindauer, 15 d))
SEED = 42
Q = pdm.Q_PRIMARY                 # 0.50
DAY_MS = 86_400_000

_ST = []
def st(name, cond, detail=""):
    _ST.append({"name": name, "ok": bool(cond), "detail": str(detail)})
    if not cond:
        print(f"  [SELFTEST FAIL] {name}: {detail}", flush=True)

def st_summary():
    n_ok = sum(1 for s in _ST if s["ok"])
    return {"n_ok": n_ok, "n_total": len(_ST), "all_ok": n_ok == len(_ST), "details": _ST}

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def fmt_utc(ms):
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M")

# ------------------------------------------------------------------- Purge/Embargo
def fold_edges(n, k):
    return [int(x) for x in np.linspace(0, n, k + 1)]

def leg_purge_embargo(t, leg, edges, f, G_ms):
    """Train-Maske für Test-Fold f: Bein-Purge (kein leg_id in beiden) + Zeit-Embargo G
    beidseitig der Fold-Grenzen (D-43: max(mediane Beindauer, 15 d))."""
    n = len(t)
    a, b = edges[f], edges[f + 1]
    test = np.zeros(n, dtype=bool); test[a:b] = True
    fs, fe = t[a], t[b - 1]
    lt = np.unique(leg[test]); lt = lt[lt >= 0]
    keep = (t < fs - G_ms) | (t > fe + G_ms)
    keep &= ~np.isin(leg, lt)
    return keep & ~test, test, (int(fs), int(fe))

# ------------------------------------------------------------------- Hauptlauf
def main():
    t_start = time.time()
    print("=== M4 Purged-CV (D-43) + Lernkurve (D-41a) + Shift-Absorption (D-44a) ===", flush=True)
    print("Registrierung: WP-037 §15 · Nur Selektion (D-21) · Parallel zu v6-G3 (OMP=1, nice)", flush=True)
    os.makedirs(OUT_CV, exist_ok=True)

    # Daten — identischer Load wie phase_d_modeling.main (P-1: read-only)
    M2 = pdm.M2
    S = np.lib.format.open_memmap(os.path.join(M2, "S_total.npy"), mode="r")
    t_rows = np.load(os.path.join(M2, "times.npy")).astype(np.int64)
    T12, C12 = pdm.load_scale("12h")

    print("build_dataset (12h, k3, kanonischer Pfad) …", flush=True)
    ds = pdm.build_dataset(pdm.MAIN_SCALE, pdm.K_PRIMARY, t_rows, S)
    sel = ds["sel_m"]
    t = ds["t_all"][sel]
    rs = ds["rows"][sel]
    X0 = ds["m0"][sel]
    leg = ds["leg_id"][sel]
    y_all = {"amp": ds["y_amp"][sel], "dur": ds["y_dur"][sel]}
    n = len(t)
    print(f"Zeilen (Selektion): {n} · Beine: {ds['n_legs']} · TPs: {ds['n_tps']}", flush=True)

    print("m1_features (391) …", flush=True)
    X1 = pdm.m1_features(rs, t, S, T12, C12)

    # --- Embargo-Gap: mediane Beindauer (12h k3, Beine ab Selektionsstart) vs. 15 d
    durs_ms = np.array([L["dur_h"] * 3_600_000.0 for L in ds["legs"] if L["t0"] < pdm.SEL_END])
    med_dur_ms = float(np.median(durs_ms)) if len(durs_ms) else 0.0
    G_ms = max(med_dur_ms, float(EMBARGO_MIN_MS))
    print(f"Embargo G = max(mediane Beindauer {med_dur_ms / DAY_MS:.2f} d, 15 d) = {G_ms / DAY_MS:.2f} d", flush=True)

    # Shift-Offsets EINMAL ziehen (deterministisch, registriert) — vor den Self-Tests (t6)
    rng = np.random.default_rng(SEED)
    shifts_d = sorted(float(x) for x in rng.uniform(*SHIFT_DAYS, N_SHIFTS))

    # --- Self-Tests (Gate VOR den Fits — Fail = kein Fit, nur Error-Report)
    st("t1_shape_sort", n > 1000 and bool(np.all(np.diff(t) > 0)) and
        all(np.isfinite(y_all[k]).all() for k in y_all), f"n={n}")
    st("t2_nur_selektion", int(t.max()) < int(pdm.SEL_END), f"max={fmt_utc(t.max())} < SEL_END")
    edges = fold_edges(n, K_FOLDS)
    st("t7_folds_deterministisch", edges == fold_edges(n, K_FOLDS) and len(edges) == K_FOLDS + 1,
        f"edges={edges}")
    worst_gap = None; worst_inter = None
    for f in range(K_FOLDS):
        train, test, (fs, fe) = leg_purge_embargo(t, leg, edges, f, G_ms)
        ti, tt_ = t[train], t[test]
        # t3: beide Train-Segmente halten G Abstand zur Test-Fold
        left = ti[ti < fs]; right = ti[ti > fe]
        g1 = (fs - left.max()) if len(left) else np.inf
        g2 = (right.min() - fe) if len(right) else np.inf
        gap = min(g1, g2)
        inter = len(np.intersect1d(np.unique(leg[train][leg[train] >= 0]),
                                   np.unique(leg[test][leg[test] >= 0])))
        worst_gap = gap if worst_gap is None else min(worst_gap, gap)
        worst_inter = inter if worst_inter is None else max(worst_inter, inter)
    st("t3_embargo_zeit", worst_gap >= G_ms, f"min gap={worst_gap / DAY_MS:.2f} d ≥ {G_ms / DAY_MS:.2f} d")
    st("t4_bein_purge", worst_inter == 0, f"max |legs∩| über Folds = {worst_inter}")
    yy = np.array([0.1, 0.5, 0.9]); st("t5_pinball_sanity",
        pdm.pinball(yy, yy, 0.5) == 0.0 and pdm.pinball(yy, np.full(3, 0.5), 0.5) > 0.0, "perfekt=0")
    j0 = np.searchsorted(t, t - shifts_d[0] * DAY_MS, side="right") - 1
    ok0 = j0 >= 0
    st("t6_shift_zeitreu", shifts_d[0] >= SHIFT_DAYS[0] and bool(np.all(j0[ok0] < np.arange(n)[ok0])),
        f"Δ_min={shifts_d[0]:.1f} d · j[i] < i für alle validen Zeilen")
    st_res = st_summary()
    print(f"Self-Tests: {st_res['n_ok']}/{st_res['n_total']}", flush=True)

    report = {
        "meta": {
            "what": "D-43 Purged-CV + D-41a Lernkurve + D-44a Shift-Absorption (nachgeholt, WP-037 §15)",
            "date_utc": datetime.now(timezone.utc).isoformat(),
            "cell": "k3 x p50 x {amp,dur} @ 12h — NUR Selektion (D-21, OOS unberührt)",
            "seed": SEED, "k_folds": K_FOLDS, "embargo_ms": int(G_ms),
            "embargo_rule": f"max(mediane Beindauer {med_dur_ms / DAY_MS:.3f} d, 15 d)",
            "n_rows_sel": int(n), "n_legs": int(ds["n_legs"]), "n_tps": int(ds["n_tps"]),
            "d38_anchor_12h": pdm.D38_ANCHOR_K3.get("12h"),
            "inputs_sha256": {
                "out/m2/S_total.npy": sha256_file(os.path.join(M2, "S_total.npy")),
                "out/m2/times.npy": sha256_file(os.path.join(M2, "times.npy")),
                "data/BTCUSDT_12h.npy": sha256_file(os.path.join(TPF_ROOT, "data", "BTCUSDT_12h.npy")),
            },
            "prereg": "siehe Modul-Header (fixiert vor Lauf) · Shift-Null = Rolfs Prüfung (Runde 2)",
            "parallel": "v6-G3-Lauf unberührt (OMP=1, nice, kein LLM/GPU-Kontakt)",
        },
        "self_tests": st_res,
    }
    rp = os.path.join(OUT_CV, "m4_cv_report.json")
    sp = os.path.join(OUT_CV, "m4_cv_summary.md")

    def write():
        with open(rp, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        lines = ["# M4 Purged-CV (D-43) — Summary", "",
                 f"*{report['meta']['date_utc']} · {report['meta']['cell']} · "
                 f"Embargo {G_ms / DAY_MS:.2f} d · K={K_FOLDS} · Seed {SEED}*", ""]
        if "purged_cv" in report:
            for tgt, r in report["purged_cv"].items():
                lines.append(f"## {tgt}: relativer CV-Gain M1 vs M0 = **{r['rel_gain_mean'] * 100:+.2f} %** "
                             f"(IS-Kanonisch: {r['is_ref']['rel_gain_is'] * 100:+.2f} %) · "
                             f"Folds: {['%+.1f' % (g * 100) for g in r['rel_gain_folds']]}")
            if "shift_null" in report:
                for tgt2, r in report["shift_null"].items():
                    lines.append(f"\n## Shift-Null {tgt2} (20 Verschiebungen 30–180 d): p_emp = **{r['p_emp']:.3f}** · "
                                 f"absorbiert (≥ 90 % Marge): **{r['absorbed_frac'] * 100:.0f} %** · "
                                 f"Shift-Gain-Median {r['shift_gain_median'] / r['real_gain_abs'] * r['real_gain_rel'] * 100:+.2f} % "
                                 f"rel vs. echt {r['real_gain_rel'] * 100:+.2f} %")
            if "lernkurve" in report:
                lines.append("\n## Lernkurve (D-41a, Eval = Fold 5)")
                for tgt, r in report["lernkurve"].items():
                    lines.append(f"- {tgt}: " + " · ".join(
                        f"{int(fr * 100)} %: {g * 100:+.1f} %" for fr, g in r["rel_gain_by_frac"]))
        with open(sp, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

    if not st_res["all_ok"]:
        report["error"] = "Self-Tests nicht alle grün — KEIN Fit ausgeführt (F-8-Muster)."
        write()
        print(f"ABBRUCH: {st_res['n_ok']}/{st_res['n_total']} — s. {rp}", flush=True)
        return 1

    # --- Referenz: kanonischer In-Sample-Kontrast (out/phase_d_repaired, read-only)
    is_ref = {}
    try:
        with open(os.path.join(TPF_ROOT, "out", "phase_d_repaired", "phase_d_report.json")) as f:
            rep_d = json.load(f)
        for tgt in ("amp", "dur"):
            c = rep_d["selection"]["k3"]["cells"][f"k3_{tgt}_q50"]
            is_ref[tgt] = {"pinball_m1": c["pinball_m1"], "pinball_m0": c["pinball_m0"],
                           "rel_gain_is": (c["pinball_m0"] - c["pinball_m1"]) / c["pinball_m0"]}
    except Exception as e:  # Referenz ist Beilage, kein Gate
        is_ref = {t2: {"error": str(e)} for t2 in ("amp", "dur")}

    # --- 1) PURGED-CV (D-43): 5 Folds × (M1+M0) × 2 Ziele
    print("\n=== 1) PURGED-CV (D-43) ===", flush=True)
    cv = {}
    for tgt, y in y_all.items():
        folds_rel, folds_abs, pin1s, pin0s = [], [], [], []
        for f in range(K_FOLDS):
            t0 = time.time()
            train, test, _ = leg_purge_embargo(t, leg, edges, f, G_ms)
            itr, ite = np.where(train)[0], np.where(test)[0]
            m1 = pdm.make_model(Q).fit(X1[itr], y[itr])
            p1 = pdm.pinball(y[ite], m1.predict(X1[ite]), Q)
            m0 = pdm.make_model(Q).fit(X0[itr], y[itr])
            p0 = pdm.pinball(y[ite], m0.predict(X0[ite]), Q)
            rel = (p0 - p1) / p0
            folds_rel.append(rel); folds_abs.append(p0 - p1); pin1s.append(p1); pin0s.append(p0)
            print(f"  {tgt} fold{f + 1}/{K_FOLDS}: rel_gain={rel * 100:+.2f} % "
                  f"(pin M1={p1:.5f} M0={p0:.5f}, n_tr={len(itr)}, n_te={len(ite)}, {time.time() - t0:.0f}s)", flush=True)
        cv[tgt] = {"rel_gain_folds": folds_rel, "abs_gain_folds": folds_abs,
                   "pinball_m1_folds": pin1s, "pinball_m0_folds": pin0s,
                   "rel_gain_mean": float(np.mean(folds_rel)), "abs_gain_mean": float(np.mean(folds_abs)),
                   "is_ref": is_ref.get(tgt, {})}
        print(f"  → {tgt}: CV-rel-Gain {np.mean(folds_rel) * 100:+.2f} % (IS-ref "
              f"{is_ref.get(tgt, {}).get('rel_gain_is', float('nan')) * 100:+.2f} %)", flush=True)
    report["purged_cv"] = cv
    write(); gc.collect()

    # --- 2) SHIFT-NULL + D-44a ABSORPTION (Rolfs Prüfung, registriert)
    print(f"\n=== 2) SHIFT-NULL ({N_SHIFTS} Verschiebungen, Subsample 1/{SUBSAMPLE}, Split: Test=Fold {K_FOLDS}) ===", flush=True)
    tr_all, te_all, _ = leg_purge_embargo(t, leg, edges, K_FOLDS - 1, G_ms)
    itr = np.where(tr_all)[0][::SUBSAMPLE]
    ite = np.where(te_all)[0]
    shift_res = {}
    for tgt, y in y_all.items():
        m0 = pdm.make_model(Q).fit(X0[itr], y[itr])
        p0 = pdm.pinball(y[ite], m0.predict(X0[ite]), Q)          # Grundlinie echt
        m1r = pdm.make_model(Q).fit(X1[itr], y[itr])
        gain_real = p0 - pdm.pinball(y[ite], m1r.predict(X1[ite]), Q)
        gains = []
        for si, dd in enumerate(shifts_d):
            ts = time.time()
            j = np.searchsorted(t, t - dd * DAY_MS, side="right") - 1   # zeitreu: State ≥ Δ alt
            ok = j >= 0
            jtr, jte = j[itr][ok[itr]], j[ite][ok[ite]]
            itr_v, ite_v = itr[ok[itr]], ite[ok[ite]]
            m1s = pdm.make_model(Q).fit(X1[jtr], y[itr_v])
            gains.append(p0 - pdm.pinball(y[ite_v], m1s.predict(X1[jte]), Q))
            if (si + 1) % 5 == 0 or si == N_SHIFTS - 1:
                print(f"  {tgt} shift {si + 1}/{N_SHIFTS} (Δ={dd:.0f} d): gain={gains[-1] / p0 * 100:+.2f} % rel", flush=True)
        gains = np.array(gains)
        shift_res[tgt] = {
            "shift_days": [round(d, 1) for d in shifts_d],
            "real_gain_rel": gain_real / p0, "shift_gain_rel": (gains / p0).tolist(),
            "real_gain_abs": gain_real, "shift_gain_median": float(np.median(gains)),
            "p_emp": float((gains >= gain_real).mean()),
            "absorbed_frac": float((gains >= ABS_MARGIN * gain_real).mean()),
            "n_sub_train": int(len(itr)), "n_sub_test": int(len(ite)),
        }
        r = shift_res[tgt]
        print(f"  → {tgt}: echt {r['real_gain_rel'] * 100:+.2f} % · Shift-Median "
              f"{r['shift_gain_median'] / p0 * 100:+.2f} % · p_emp={r['p_emp']:.3f} · "
              f"absorbiert {r['absorbed_frac'] * 100:.0f} %", flush=True)
    report["shift_null"] = shift_res
    report["d44a_absorption_margin"] = ABS_MARGIN
    write(); gc.collect()

    # --- 3) LERNKURVE (D-41a): Eval = Fold 5 (jüngster Block)
    print(f"\n=== 3) LERNKURVE (D-41a) — Eval = Fold {K_FOLDS} ===", flush=True)
    curve = {}
    for tgt, y in y_all.items():
        rows_r = []
        for fr in CURVE_FRACS:
            k = max(1000, int(fr * len(itr)))
            itr_k = itr[:k]                                     # früheste k Zeilen
            m1 = pdm.make_model(Q).fit(X1[itr_k], y[itr_k])
            p1 = pdm.pinball(y[ite], m1.predict(X1[ite]), Q)
            m0 = pdm.make_model(Q).fit(X0[itr_k], y[itr_k])
            p0c = pdm.pinball(y[ite], m0.predict(X0[ite]), Q)
            rows_r.append((fr, (p0c - p1) / p0c))
            print(f"  {tgt} {int(fr * 100)} % (n={k}): rel_gain={rows_r[-1][1] * 100:+.2f} %", flush=True)
        curve[tgt] = {"fracs": list(CURVE_FRACS), "rel_gain_by_frac": rows_r}
    report["lernkurve"] = curve
    report["meta"]["elapsed_s"] = round(time.time() - t_start, 1)
    write()
    print(f"\nFERTIG in {report['meta']['elapsed_s']} s → {rp}", flush=True)
    return 0

if __name__ == "__main__":
    sys.exit(main())
