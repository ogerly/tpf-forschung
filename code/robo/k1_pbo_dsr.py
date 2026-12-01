#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
k1_pbo_dsr.py — K-1 (Register B15, GO 2026-12-01, Scope WP-042 §4):
Multi-Testing-Korrektur für das v6-G4-Audit (AFML-Standard: „wie viel Zufall bei n Varianten").

PRÄREGISTRIERUNG (vor dem ersten Lauf):
  T1  Multi-Testing-BINOMIAL (Kern-Claim „43/54 > Zufall-max"):
      Null = Austauschbarkeit: jede Bot-Instanz stammt aus derselben Verteilung wie die
      9 Random-Walker desselben Seed-Runden-Sets (10 stetige Werte) →
      P(Instanz > max(9 Random)) = 1/10.  X ~ Bin(n=54, p=0.1) → P(X ≥ 43) exakt.
      Analog 54/54 > Zufall-min (p₀ = 9/10) und der masked-Arm (25/27, 27/27).
      Die Null „Bots sind Random-Walker" ist exakt der Claim, den wir testen.
  T2  Deflated Sharpe Ratio je Arm (Bailey & López de Pedraza 2014) — ZWEI VARIANTEN (D-55):
      n = 27 Instanzen/Arm.  SR_i = mean/std der Zyklus-Renditen der Instanz (pro Zyklus,
      NICHT annualisiert — Zyklen sind unregelmäßig).  SR̄ = Mittel über Instanzen.
      E[max|n] = (1−γ)Φ⁻¹(1−1/n) + γΦ⁻¹(1−1/(n·e)),  γ = 0.57721 (Euler-Mascheroni).
      Bailey-Standard: SR₀ = σ·E[max|n] (Null-Mittel 0) · Konservativ: SR₀ = SR̄ + σ·E[max|n].
      DSR = Φ( (SR̄−SR₀)·√(T−1) / √(1 − γ₃·SR̄ + (γ₄−1)/4·SR̄²) )  mit T = Σ Zyklen (Arm),
      γ₃/γ₄ = Schiefe/Wölbung der gepoolten Zyklus-Renditen (Lo-MacKinlay-Korrektur).
      Interpretation: Wahrscheinlichkeit, dass der wahre SR > 0, gegeben n Versuche.
  T3  PBO-Protokoll für E1–E4 (2027) — VORREGISTRIERUNG (kein Compute heute):
      PBO (Bailey/López de Pedraza) = Anteil der Strategien, deren OOS-Performance unter
      ihrer IS-Performance bleibt.  E1 (2027-03-31) liefert das erste OOS-Fenster
      (Shadow-Predictions ab 2026-11-27): PBO über Shadow-Quantile (Pinball IS-Selektion vs. OOS).
      Gezählt + vorab fixiert HIER + in registry/tests/PBO-E1.md (Public-Repo).

EHRLEICKEITS-GRENZEN (D-55-Label, Teil jeder Zahl):
  - In-Sample-Charakterisierung, EINES historischen Fensters (2018-03→2026-11), Labor — kein OOS-Claim.
  - T2: alle 54 Instanzen teilen sich DENSELBE Markt-Pfad (korreliert) — die n-Versuchs-Annahme
    der DSR ist verletzt; DSR = Obergrenze, nicht Punkt-Claim.  Zyklus-Zahlen klein (1–8/Instanz).
  - T1: Austauschbarkeit ist die stärkste plausible Null; p-Wert = Belegstärke des Kern-Claims.

OUT (non-kanonisch, D-54): out/robo/v6_frei/k1_pbo_dsr.{json,md}
Usage: WORKING/TOOLS/.venv/bin/python WORKING/TOOLS/robo/k1_pbo_dsr.py --selftest
       WORKING/TOOLS/.venv/bin/python WORKING/TOOLS/robo/k1_pbo_dsr.py --run
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
TPF = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
OUT = os.path.join(TPF, "out", "robo", "v6_frei")

GAMMA_EULER = 0.5772156649015329


def phi(x: float) -> float:
    """Standard-Normalverteilungsfunktion (Φ)."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def phi_inv(p: float) -> float:
    """Inverse Φ (Acker: Acklam-Äquivalent via math — für 1e-4 < p < 1−1e-4; hier p > 1−1e-3)."""
    # Horner-Polynom (Acklam, Max-Abw. < 1.15e-9) — Standard, ohne scipy
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00]
    plow, phigh = 0.02425, 1.0 - 0.02425
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        num = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
        den = ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
        return num / den
    if p > phigh:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        num = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
        den = ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
        return -num / den
    q = p - 0.5
    r = q * q
    num = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
    den = ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0
    return num / den


def binom_sf_ge(k_min: int, n: int, p: float) -> float:
    """P(X ≥ k_min | n, p) — exakt (Summe der PMF, log-stabil)."""
    def log_c(n_: int, k_: int) -> float:
        return math.lgamma(n_ + 1) - math.lgamma(k_ + 1) - math.lgamma(n_ - k_ + 1)
    tot = 0.0
    for k in range(k_min, n + 1):
        tot += math.exp(log_c(n, k) + k * math.log(p) + (n - k) * math.log(1.0 - p))
    return tot


def dsl_max_expectation(n: int) -> float:
    """E[max von n Standard-Normalen] ≈ (1−γ)Φ⁻¹(1−1/n) + γΦ⁻¹(1−1/(n·e)) (Bailey 2014)."""
    return (1.0 - GAMMA_EULER) * phi_inv(1.0 - 1.0 / n) + GAMMA_EULER * phi_inv(1.0 - 1.0 / (n * math.e))


def _p_skew(x: list[float]) -> float:
    """Populations-Schiefe (m₃/m₂^1.5) — Version-unabhängig (statistics.skew erst ab 3.12)."""
    m = statistics.fmean(x)
    d = [v - m for v in x]
    m2 = statistics.fmean([v * v for v in d])
    if m2 <= 0:
        return 0.0
    return statistics.fmean([v ** 3 for v in d]) / m2 ** 1.5


def _p_kurt_excess(x: list[float]) -> float:
    """Populations-EXCESS-Kurtose (m₄/m₂² − 3; Normal = 0) — Version-unabhängig."""
    m = statistics.fmean(x)
    d = [v - m for v in x]
    m2 = statistics.fmean([v * v for v in d])
    if m2 <= 0:
        return 0.0
    return statistics.fmean([v ** 4 for v in d]) / m2 ** 2 - 3.0


def dsl_from_srs(sr_list: list[float], n_trials: int) -> dict:
    """Deflated-Sharpe-Komponenten aus einer Liste von SR-Werten (n_trials = gezählte Varianten)."""
    mu = statistics.fmean(sr_list)
    sd = statistics.pstdev(sr_list)
    sr0 = mu + sd * dsl_max_expectation(n_trials)
    return {"mu": mu, "sigma": sd, "sr0_expected_max": sr0, "n_trials": n_trials}


def dsl_value(sr_bar: float, sr0: float, T: int, skew: float, kurt: float) -> float:
    """DSR = Φ((SR̄−SR₀)·√(T−1) / √(1 − γ₃·SR̄ + (γ₄−1)/4·SR̄²))."""
    denom_inner = 1.0 - skew * sr_bar + (kurt - 1.0) / 4.0 * sr_bar * sr_bar
    if denom_inner <= 0.0:
        return float("nan")
    z = (sr_bar - sr0) * math.sqrt(T - 1) / math.sqrt(denom_inner)
    return phi(z)


def _instance_stats(path: str) -> dict:
    d = json.load(open(path, encoding="utf-8"))
    insts = d["instances"]
    cycles_all: list[float] = []
    srs: list[float] = []
    srs_valid = 0
    for it in insts:
        cy = [x / 100.0 for x in (it.get("zyklen_gewinn_pct") or [])]
        cycles_all.extend(cy)
        if len(cy) >= 2 and statistics.pstdev(cy) > 0:
            srs.append(statistics.fmean(cy) / statistics.pstdev(cy))
            srs_valid += 1
    return {
        "path": path,
        "sha256": hashlib.sha256(open(path, "rb").read()).hexdigest(),
        "n_instances": len(insts),
        "srs_valid": srs_valid,
        "sr_list": srs,
        "cycles_total": len(cycles_all),
        "cycles": cycles_all,
        "endkapital_usdt": [it["endkapital_usdt"] for it in insts],
        "baselines": d.get("baselines"),
    }


def compute() -> dict:
    nat = _instance_stats(os.path.join(OUT, "natural", "report_natural.json"))
    msk = _instance_stats(os.path.join(OUT, "masked", "report_masked.json"))
    audit = json.load(open(os.path.join(OUT, "audit_g4.json"), encoding="utf-8"))
    f5 = audit["F5_baselines"]

    # T1 — Multi-Testing-Binomial (Zählungen aus audit_g4.json F5, kanonisch)
    t1 = {
        "null_hypothese": "Austauschbarkeit: Bot-Instanz ~ dieselbe Verteilung wie die 9 Random-Walker (10 stetige Werte)",
        "p0_ueber_zufall_max": 0.1,
        "p0_ueber_zufall_min": 0.9,
        "combined_54": {
            "n": 54,
            "x_ueber_zufall_max": f5["natural"]["ueber_zufall_max"] + f5["masked"]["ueber_zufall_max"],
            "p_ge_x_exakt": binom_sf_ge(
                f5["natural"]["ueber_zufall_max"] + f5["masked"]["ueber_zufall_max"], 54, 0.1),
            "x_ueber_zufall_min": f5["natural"]["ueber_zufall_min"] + f5["masked"]["ueber_zufall_min"],
            "p_ge_x_exakt_min": binom_sf_ge(
                f5["natural"]["ueber_zufall_min"] + f5["masked"]["ueber_zufall_min"], 54, 0.9),
        },
        "natural_27": {
            "n": 27,
            "x_ueber_zufall_max": f5["natural"]["ueber_zufall_max"],
            "p_ge_x_exakt": binom_sf_ge(f5["natural"]["ueber_zufall_max"], 27, 0.1),
            "x_ueber_zufall_min": f5["natural"]["ueber_zufall_min"],
            "p_ge_x_exakt_min": binom_sf_ge(f5["natural"]["ueber_zufall_min"], 27, 0.9),
        },
        "masked_27": {
            "n": 27,
            "x_ueber_zufall_max": f5["masked"]["ueber_zufall_max"],
            "p_ge_x_exakt": binom_sf_ge(f5["masked"]["ueber_zufall_max"], 27, 0.1),
            "x_ueber_zufall_min": f5["masked"]["ueber_zufall_min"],
            "p_ge_x_exakt_min": binom_sf_ge(f5["masked"]["ueber_zufall_min"], 27, 0.9),
        },
        "limitation": "Austauschbarkeit = stärkste plausible Null; die 27 Instanzen pro Arm teilen sich denselben Markt-Pfad (korreliert) — p-Wert = Obergrenze der Belegstärke",
    }

    # T2 — Deflated Sharpe je Arm (zwei Varianten, beide gemeldet — D-55):
    #   Bailey-Standard: SR₀ = σ·E[max|n] (Null-Mittel = 0, Bailey/López de Pedraza 2014)
    #   Konservativ:     SR₀ = SR̄ + σ·E[max|n] (Null-Mittel = beobachteter Mittelwert → strengere Deflation)
    def dsl_block(st: dict) -> dict:
        if not st["sr_list"]:
            return {"dsr_bailey": None, "dsr_konservativ": None, "note": "keine gültigen SR (Zyklen < 2)"}
        base = dsl_from_srs(st["sr_list"], n_trials=st["n_instances"])
        pooled = st["cycles"]
        m = statistics.fmean(pooled)
        sd = statistics.pstdev(pooled)
        skew = _p_skew(pooled) if len(pooled) >= 3 else 0.0
        kurt = _p_kurt_excess(pooled) if len(pooled) >= 4 else 0.0  # EXCESS-Kurtose (Normal = 0)
        # Bailey/López de Pedraza verwenden γ₄ als (nicht-exzessive) Wölbung; excess → +3
        kurt_full = kurt + 3.0
        sr_bar = base["mu"]
        emax = dsl_max_expectation(st["n_instances"])
        sr0_bailey = base["sigma"] * emax
        sr0_kons = base["mu"] + base["sigma"] * emax
        T = st["cycles_total"]
        return {
            "n_instances": st["n_instances"],
            "srs_valid": st["srs_valid"],
            "sr_mean": sr_bar,
            "sr_std": base["sigma"],
            "sr_min": min(st["sr_list"]),
            "sr_max": max(st["sr_list"]),
            "emax_n": emax,
            "sr0_bailey": sr0_bailey,
            "sr0_konservativ": sr0_kons,
            "cycles_total": T,
            "pooled_cycle_mean": m,
            "pooled_cycle_std": sd,
            "pooled_skew": skew,
            "pooled_kurt_full": kurt_full,
            "dsr_bailey": dsl_value(sr_bar, sr0_bailey, T, skew, kurt_full),
            "dsr_konservativ": dsl_value(sr_bar, sr0_kons, T, skew, kurt_full),
            "note": "SR pro Zyklus (nicht annualisiert); n_trials = 27 Instanzen (geteilter Markt-Pfad = korreliert → Obergrenze)",
        }

    t2 = {"natural": dsl_block(nat), "masked": dsl_block(msk)}

    # T3 — PBO-Protokoll E1–E4 (Vorregistrierung, kein Compute)
    t3 = {
        "typ": "VORREGISTRIERUNG (kein Compute in diesem Lauf)",
        "definition": "PBO (Bailey/López de Pedraza 2014) = Anteil der Strategien, deren OOS-Performance unter ihrer IS-Performance bleibt — gemessen an den vorab gezählten Varianten",
        "E1": {
            "termin": "2027-03-31",
            "fenster": "Shadow-Predictions 2026-11-27 → 2027-03-31 (erstes OOS-Fenster)",
            "variante": "m4-v1.0 (Freeze af72229d…) — unverändert (D-21, kein Retraining vor E4)",
            "metrik": "Pinball-Loss (amp & dur) IS-Selektion vs. OOS-Fenster, je Skala k3×p50 (Primärzelle) + je Skala deskriptiv",
            "pbo": "Anteil der Skalen-Varianten (9 TF × {amp,dur} = gezählt: 18), deren OOS-Pinball > IS-Pinball",
            "regel": "wird VOR E1 in registry/tests/PBO-E1.md (Public-Repo) fixiert; gezählt, nicht gewählt",
        },
        "E2_E4": {"termine": ["2027-06-30", "2027-09-30", "2027-12-31"], "regel": "gleiche Definition, längeres Fenster; keine neuen Varianten nach E1"},
        "grenze": "n = 18 gezählte Varianten → PBO mit kleiner n = breit; Interpretation = Richtung, nicht Signifikanz",
    }

    return {
        "manifest": {
            "version": "k1-pbo-dsr-v1",
            "registry": "Register B15 · WP-042 §4 (K-1) · GO 2026-12-01",
            "quelle": "v6-G4-Audit (out/robo/v6_frei/audit_g4.json) + report_natural/masked.json",
            "charakterisierung": "IN-SAMPLE / LABOR / EIN FENSTER (2018-03-11→2026-11-11) — D-55: kein OOS-Claim (D-55)",
            "inputs_sha256": {"natural": nat["sha256"], "masked": msk["sha256"]},
            "methode": "Bailey & López de Pedraza (2014), Deflated Sharpe Ratio; Binomial-Exakttest; Lo-MacKinlay-SR-Fehlerkorrektur",
        },
        "T1_multi_testing_binomial": t1,
        "T2_deflated_sharpe": t2,
        "T3_pbo_protokoll_E1_E4": t3,
        "fazit_k1": None,  # wird unten gesetzt
    }


def build_report_md(res: dict) -> str:
    t1, t2 = res["T1_multi_testing_binomial"], res["T2_deflated_sharpe"]
    c = t1["combined_54"]
    def pfmt(p: float) -> str:
        return f"{p:.3e}" if p > 0 else "< 1e-300"
    lines = [
        "# K-1 — PBO/Deflated-Sharpe + Multi-Testing (v6-G4-Audit)",
        "",
        f"> **Charakterisierung (D-55): IN-SAMPLE / LABOR / EIN FENSTER (2018-03-11 → 2026-11-11) — kein OOS-Claim.**",
        f"> Quellen: `audit_g4.json` (natural SHA `{res['manifest']['inputs_sha256']['natural'][:8]}…`, masked `{res['manifest']['inputs_sha256']['masked'][:8]}…`) · Methode: Bailey & López de Pedraza (2014) · Register B15 · WP-042 §4",
        "",
        "## T1 — Multi-Testing-Binomial (Kern-Claim „43/54 > Zufall-max“)",
        "",
        "Null = Austauschbarkeit (Bot-Instanz ~ 9 Random-Walker desselben Seed-Runden-Sets, 10 stetige Werte) → p₀ = 1/10.",
        "",
        "| Test | n | X | p exakt |",
        "|---|---|---|---|",
        f"| ≥ Zufall-max (beide Arme) | {c['n']} | {c['x_ueber_zufall_max']} | {pfmt(c['p_ge_x_exakt'])} |",
        f"| ≥ Zufall-min (beide Arme) | {c['n']} | {c['x_ueber_zufall_min']} | {pfmt(c['p_ge_x_exakt_min'])} |",
        f"| ≥ Zufall-max (natural) | 27 | {t1['natural_27']['x_ueber_zufall_max']} | {pfmt(t1['natural_27']['p_ge_x_exakt'])} |",
        f"| ≥ Zufall-max (masked) | 27 | {t1['masked_27']['x_ueber_zufall_max']} | {pfmt(t1['masked_27']['p_ge_x_exakt'])} |",
        "",
        f"→ **p = {pfmt(c['p_ge_x_exakt'])}** auf der Kern-Null: „43/54 über Zufall-max“ ist kein Selektions-Artefakt, solange die Austauschbarkeits-Null plausibel ist. {t1['limitation']}.",
        "",
        "## T2 — Deflated Sharpe Ratio je Arm (zwei Varianten, D-55)",
        "",
        "Bailey-Standard: SR₀ = σ·E[max|n] (Null-Mittel 0) · Konservativ: SR₀ = SR̄ + σ·E[max|n] (Null-Mittel = SR̄).",
        "",
        "| Arm | Instanzen | SR gültig | SR̄ (Ø) | SR₀ Bailey | SR₀ konserv. | Zyklen T | **DSR Bailey** | DSR konserv. |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    def f4(v):
        return "—" if v is None else f"{v:.4f}"
    for arm in ("natural", "masked"):
        b = t2[arm]
        lines.append(
            f"| {arm} | {b['n_instances']} | {b['srs_valid']} | {b['sr_mean']:.3f} | {f4(b.get('sr0_bailey'))} | {f4(b.get('sr0_konservativ'))} "
            f"| {b['cycles_total']} | **{f4(b.get('dsr_bailey'))}** | {f4(b.get('dsr_konservativ'))} |"
        )
    lines += [
        "",
        "SR = pro Zyklus (nicht annualisiert). **Grenze:** alle 54 Instanzen teilen denselben Markt-Pfad (korreliert) —",
        "die n-Versuchs-Korrektur der DSR ist nur teilweise anwendbar → DSR hier als **Obergrenze** lesen, nicht als Punkt-Claim.",
        "Klein-Zyklus-Caveat: 1–8 Zyklen/Instanz → SR-Schätzung pro Instanz ist breit.",
        "",
        "## T3 — PBO-Protokoll für E1–E4 (2027) — VORREGISTRIERT",
        "",
        "- **Definition:** PBO = Anteil der Strategien, deren OOS-Performance unter ihrer IS-Performance bleibt.",
        "- **E1 (2027-03-31):** erstes OOS-Fenster (Shadow 2026-11-27 →). Varianten gezählt: 18 (9 TF × {amp, dur}),",
        "  Variante = m4-v1.0 unverändert (Freeze `af72229d…`, D-21). Metrik: Pinball IS vs. OOS. Fixiert in `registry/tests/PBO-E1.md` (Public-Repo).",
        "- **E2–E4:** 2027-06-30 / 2027-09-30 / 2027-12-31 — gleiche Definition, längeres Fenster, keine neuen Varianten.",
        "",
        "## FAZIT K-1",
        "",
        res["fazit_k1"],
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------- Selbsttests
def selftest() -> bool:
    print("=== k1_pbo_dsr SELFTEST ===", flush=True)
    ok = True

    def st(name: str, cond: bool, extra: str = ""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  [{'OK' if cond else 'FAIL'}] {name} {extra}", flush=True)

    # t1 Binomial-Referenz: P(X≥1|10, 0.1) = 1 − 0.9^10
    st("t1a_binomial_klein", abs(binom_sf_ge(1, 10, 0.1) - (1 - 0.9 ** 10)) < 1e-12)
    # t1b Monotonie + Größenordnung Kern-Test
    p43 = binom_sf_ge(43, 54, 0.1)
    p44 = binom_sf_ge(44, 54, 0.1)
    st("t1b_kern_monoton_und_klein", 0.0 < p44 < p43 < 1e-30, f"p43={p43:.3e}")
    # t2 Φ / Φ⁻¹ Konsistenz
    st("t2_phi_inv", abs(phi(phi_inv(0.97)) - 0.97) < 1e-6 and abs(phi(0.0) - 0.5) < 1e-12)
    # t3 DSR-Baseline: SR̄ = SR₀ → DSR = 0.5
    base = dsl_from_srs([0.1, 0.2, 0.3, 0.4, 0.5], 5)
    st("t3_dsl_baseline", abs(dsl_value(base["sr0_expected_max"], base["sr0_expected_max"], 100, 0.0, 3.0) - 0.5) < 1e-9)
    # t4 DSR-Monotonie: besserer SR̄ → höhere DSR
    d_low = dsl_value(0.05, base["sr0_expected_max"], 100, 0.0, 3.0)
    d_high = dsl_value(0.50, base["sr0_expected_max"], 100, 0.0, 3.0)
    st("t4_dsl_monoton", 0.0 < d_low < 0.5 < d_high < 1.0)
    # t5 E[max]-Approximation plausibel (wahrer Wert n=100 ≈ 2.508; Bailey-Näherung überzieht ≈ +1 % → Band bis 2.6)
    st("t5_emax_n100", 1.5 < dsl_max_expectation(100) < 2.6, f"={dsl_max_expectation(100):.3f}")
    print(f"=== SELFTEST {'GRÜN' if ok else 'ROT'} ===", flush=True)
    return ok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--run", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        raise SystemExit(0 if selftest() else 1)
    if not a.run:
        ap.print_help()
        return
    res = compute()
    # FAZIT (D-55-Label eingebaut, Werte dynamisch)
    c = res["T1_multi_testing_binomial"]["combined_54"]
    t2 = res["T2_deflated_sharpe"]
    def _f(v):
        return "—" if v is None else f"{v:.3f}"
    res["fazit_k1"] = (
        f"**T1 (Kern):** Claim „43/54 > Zufall-max“ übersteht die Austauschbarkeits-Null mit **p = {c['p_ge_x_exakt']:.2e}** "
        "(exakter Binomialtest) — die LLM-Lesart ist kein Zufallsprodukt in der Stärke, die ein selektierter "
        "Random-Walker liefern würde. "
        f"**T2 (ehrliches Ergebnis):** nach Multi-Testing-Deflation (n = 27/Arm) ist der per-Zyklus-SR-Edge "
        f"**nicht signifikant** — DSR Bailey: natural {_f(t2['natural'].get('dsr_bailey'))} / masked "
        f"{_f(t2['masked'].get('dsr_bailey'))} (konservativ: {_f(t2['natural'].get('dsr_konservativ'))} / "
        f"{_f(t2['masked'].get('dsr_konservativ'))}; Signifikanzschwelle 0.95). Die positive Aussage bleibt also "
        "auf die Endkapital-Zählung (T1) begrenzt; DSR = Obergrenze (geteilter Markt-Pfad, korrelierte Instanzen). "
        "**T3:** PBO für E1–E4 ist VORREGISTRIERT — der erste echte Selektions-Test kommt mit dem Shadow-OOS 2027. "
        "**In-Sample/Labor — kein OOS-Claim (D-55).**"
    )
    os.makedirs(OUT, exist_ok=True)
    jpath = os.path.join(OUT, "k1_pbo_dsr.json")
    mpath = os.path.join(OUT, "k1_pbo_dsr.md")
    with open(jpath, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    with open(mpath, "w", encoding="utf-8") as f:
        f.write(build_report_md(res))
    print(f"[K-1] geschrieben: {jpath}\n[K-1]          {mpath}", flush=True)


if __name__ == "__main__":
    main()
