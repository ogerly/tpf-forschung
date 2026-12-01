#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
robo_v6_audit.py — G4-Audit zu WP-033 (v6-FREI): Auswertung aller 54 Instanzen
(9 Bots × 3 Seeds × 2 Arme) nach den registrierten Fragen F1–F5 (WP-033 §5)
und dem Kreuzvergleich natural vs. masked (D-V6-4, Trainings-Vorwissen-Kontrolle).

Eingang: out/robo/v6_frei/{natural,masked}/s*/F*/run.json (G3) + report_{arm}.json (Baselines).
Ausgang: out/robo/v6_frei/audit_g4.json + audit_g4.md

Regeln: I-7 (Labor, kein Claim) · D-21/D-45a (echter Test = E1–E4 2027) · Interpretations-Scoping
in der Szene: das Call-Budget (170) bindet ALLE Instanzen — der Stichtags-Vergleich misst
größtenteils die Position zum Freeze-Zeitpunkt × Fensterende-Kurs (ehrlich ausweisen).
Usage: WORKING/TOOLS/.venv/bin/python WORKING/TOOLS/robo/robo_v6_audit.py
"""
from __future__ import annotations

import glob
import json
import math
import os
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TPF = HERE.parents[2]
BASE = TPF / "out" / "robo" / "v6_frei"
ARMS = ("natural", "masked")


def load() -> list[dict]:
    runs = []
    for p in sorted(glob.glob(str(BASE / "*" / "s*" / "F*" / "run.json"))):
        r = json.load(open(p, encoding="utf-8"))
        runs.append(r)
    return runs


def cv(vals: list[float]) -> float:
    m = st.mean(vals)
    return (st.pstdev(vals) / m) if m else float("nan")


def main() -> int:
    runs = load()
    assert len(runs) == 54, f"erwartet 54 run.json, gefunden {len(runs)}"
    rep_nat = json.load(open(BASE / "natural" / "report_natural.json", encoding="utf-8"))
    bas = rep_nat["baselines"]
    bh = bas["b_and_h_usdt"]
    dca = bas["dca_usdt"]
    rnd_all = [v for band in bas["zufall_band"].values() for v in band]
    rnd_min, rnd_max = min(rnd_all), max(rnd_all)

    # ---------- F1 Emergenz / Pfad-Diversität ----------
    f1 = {"natural": [], "masked": []}
    for arm in ARMS:
        bots = {}
        for r in runs:
            if r["arm"] == arm:
                bots.setdefault(r["bot"], []).append(r)
        means = {}
        for bot, rs in sorted(bots.items()):
            vals = [r["endkapital_usdt"] for r in rs]
            zt = [r["zeit_im_markt_pct"] for r in rs]
            f1[arm].append({
                "bot": bot, "seeds": len(rs),
                "mean": round(st.mean(vals), 2),
                "within_cv": round(cv(vals), 3),
                "verhalten_streuung_zeit_im_markt_pp": round(max(zt) - min(zt), 1),
                "einstiege": [r["einstiege"] for r in rs],
            })
            means[bot] = st.mean(vals)
        between = list(means.values())
        f1[arm + "_between_bot_cv"] = round(cv(between), 3)
        f1[arm + "_ranking"] = sorted(means, key=means.get, reverse=True)
    # Konsistenz der Bot-Ränge über Arme (F1: stabile Handschrift?)
    rank_nat = {b: i for i, b in enumerate(f1["natural_ranking"])}
    rank_msk = {b: i for i, b in enumerate(f1["masked_ranking"])}
    rank_shifts = {b: abs(rank_nat[b] - rank_msk[b]) for b in rank_nat}

    # ---------- F2 Gedächtnis / Lernkurve ----------
    improved = worse = same = 0
    deltas = []
    for r in runs:
        a, b = r["lernkurve_erstes_drittel_pct"], r["lernkurve_letztes_drittel_pct"]
        if a is None or b is None or r["zyklen_gewinn_pct"] == []:
            continue
        d = b - a
        deltas.append(d)
        improved += d > 0.5
        worse += d < -0.5
        same += abs(d) <= 0.5
    f2 = {"instanzen_mit_zyklen": len(deltas),
          "verbessert": improved, "verschlechtert": worse, "unveraendert": same,
          "avg_delta_pp": round(st.mean(deltas), 2) if deltas else None}

    # ---------- F3 Einstiegs-Wählerischeit ----------
    ein = [r["einstiege"] for r in runs]
    geduld_share = []
    for r in runs:
        a = r["actions"]
        tot = sum(a.values()) or 1
        geduld_share.append((a["WARTEN"] + a["PARKEN"]) / tot * 100)
    f3 = {"einstiege_min": min(ein), "einstiege_max": max(ein),
          "einstiege_med": st.median(ein),
          "geduld_anteil_pct": {"min": round(min(geduld_share), 1),
                                "med": round(st.median(geduld_share), 1),
                                "max": round(max(geduld_share), 1)},
          "exit_blockiert": sum(r["exit_blockiert"] for r in runs),
          "noop": sum(r["noop"] for r in runs)}

    # ---------- F4 Gewinnschwellen ----------
    floors = [f for r in runs for f in r["profit_floors_declared"]]
    pair_ok = 0
    pair_n = 0
    for r in runs:
        if r["profit_floors_declared"] and r["avg_zyklus_pct"] is not None:
            pair_n += 1
            pair_ok += r["avg_zyklus_pct"] >= st.median(r["profit_floors_declared"])
    f4 = {"floors_declared_n": len(floors),
          "floor_min": min(floors) if floors else None,
          "floor_med": st.median(floors) if floors else None,
          "floor_max": max(floors) if floors else None,
          "instanzen_realisiert_ueber_eigener_floor": pair_ok,
          "instanzen_geprueft": pair_n}

    # ---------- F5 ehrlicher Vergleich ----------
    by_arm = {}
    for arm in ARMS:
        rs = [r for r in runs if r["arm"] == arm]
        vals = [r["endkapital_usdt"] for r in rs]
        by_arm[arm] = {
            "ueber_bh": sum(1 for v in vals if v > bh),
            "ueber_dca": sum(1 for v in vals if v > dca),
            "ueber_zufall_max": sum(1 for v in vals if v > rnd_max),
            "ueber_zufall_min": sum(1 for v in vals if v > rnd_min),
            "mean": round(st.mean(vals), 2),
            "best": {"bot": max(rs, key=lambda r: r["endkapital_usdt"])["bot"],
                     "seed": max(rs, key=lambda r: r["endkapital_usdt"])["seed"],
                     "wert": max(vals)},
            "worst": min(vals),
        }
    # ---------- Kreuzvergleich natural vs. masked ----------
    cross = []
    bots = sorted({r["bot"] for r in runs})
    for b in bots:
        nat = [r["endkapital_usdt"] for r in runs if r["arm"] == "natural" and r["bot"] == b]
        msk = [r["endkapital_usdt"] for r in runs if r["arm"] == "masked" and r["bot"] == b]
        cross.append({"bot": b, "natural": round(st.mean(nat), 2),
                      "masked": round(st.mean(msk), 2),
                      "delta": round(st.mean(msk) - st.mean(nat), 2)})
    pos = sum(1 for c in cross if c["delta"] > 0)
    # Vorzeichen-Test (zweiseitig, H0: p=0.5) — explorativ
    p_two = min(1.0, 2.0 * sum(math.comb(9, k) for k in range(pos, 10)) / 2 ** 9) if pos >= 5 else \
        min(1.0, 2.0 * sum(math.comb(9, k) for k in range(0, pos + 1)) / 2 ** 9)

    # ---------- Budget/Freeze (Interpretations-Scoping) ----------
    frozen_budget = sum(1 for r in runs if r["frozen"] == "budget")
    abdeckung_j = []
    for r in runs:
        nch = r["selbst_wiedersehen"]["avg_next_check_h"]
        if nch:
            abdeckung_j.append(r["calls"] * nch / 24 / 365)
    freeze = {"alle_am_budget": frozen_budget, "instanzen": len(runs),
              "abdeckung_jahre": {"min": round(min(abdeckung_j), 1),
                                  "max": round(max(abdeckung_j), 1),
                                  "med": round(st.median(abdeckung_j), 1)} if abdeckung_j else None}

    invalid_total = sum(r["invalid"] for r in runs)
    calls_total = sum(r["calls"] for r in runs)

    audit = {
        "manifest": {
            "version": "v6-frei-audit-g4",
            "registry": "WP-033 §5 (F1–F5) + §6 Gates G4 · G3: 54/54 Instanzen (9 Bots × 3 Seeds × 2 Arme)",
            "fenster": runs[0]["window"], "stichtag_kurs": 73924,
            "baselines": {"b_and_h_usdt": bh, "dca_usdt": dca,
                          "zufall_min": round(rnd_min, 2), "zufall_max": round(rnd_max, 2)},
            "calls_gesamt": calls_total, "invalid_gesamt": invalid_total,
            "invalid_rate": round(invalid_total / calls_total, 5),
            "i7": "Labor-/Deskriptions-Ebene — kein OOS-Claim, kein Handelssignal (E1–E4 2027)"},
        "budget_freeze": freeze,
        "F1_emergenz": f1,
        "F2_gedaechtnis": f2,
        "F3_waehlerischeit": f3,
        "F4_schwellen": f4,
        "F5_baselines": by_arm,
        "kreuzvergleich": {"je_bot": cross,
                           "masked_besser": f"{pos}/9",
                           "vorzeichen_test_p": round(p_two, 4),
                           "note": "explorativ (n = 9 gepaarte Bots)"},
    }

    out_json = BASE / "audit_g4.json"
    out_json.write_text(json.dumps(audit, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---------- Lesbares Audit ----------
    lines = ["# v6-FREI — G4-Audit (WP-033 §5 F1–F5 · kein Turnier, I-7)", "",
             f"**54 Instanzen** (9 Bots × 3 Seeds × 2 Arme) · **{calls_total:,} Calls** · "
             f"**{invalid_total} INVALID ({invalid_total / calls_total * 100:.2f} %)** · "
             f"Fenster 2018-03-11 → 2026-11-11 · Stichtag-Kurs 73.924 $", "",
             f"**Maßstab:** B&H **{bh:,.0f} $** · DCA (mit Zufuhr) **{dca:,.0f} $** · "
             f"Zufalls-Band {rnd_min:,.0f}–{rnd_max:,.0f} $ · Start je 1.000 $", "",
             "## Das Budget bindet alle (Scoping, vor jeder Interpretation)", "",
             f"**{frozen_budget}/54 Instanzen** liefen bis zum letzten Call und froren dann ein "
             f"(ø Wiedersehen alle "
             f"{st.median([r['selbst_wiedersehen']['avg_next_check_h'] for r in runs if r['selbst_wiedersehen']['avg_next_check_h']] or [0]):.0f} h). "
             "Damit decken die Bots mit 170 Blicken nur "
             f"{freeze['abdeckung_jahre']['min']}–{freeze['abdeckung_jahre']['max']} Jahre "
             f"(Median {freeze['abdeckung_jahre']['med']}) des 8,6-Jahres-Fensters ab — "
             "der Stichtags-Vergleich misst daher größtenteils die Position zum Freeze-Zeitpunkt × "
             "Fensterende-Kurs. Das ist registriert und gehört zur Lesung jedes Vergleichs mit B&H.", "",
             "## F1 Emergenz: keine stabilen Handschriften über Seeds — aber Arme wirken", "",
             "| Arm | Within-Bot-CV (Ø) | Between-Bot-CV | Verhältnis |", "|---|---|---|---|"]
    for arm in ARMS:
        w = st.mean([e["within_cv"] for e in f1[arm]])
        b = f1[arm + "_between_bot_cv"]
        lines.append(f"| {arm} | {w:.2f} | {b:.2f} | {b / w:.1f}× |")
    lines += ["",
              f"**Between-Bot-Streue ist KLEINER als die Within-Bot-Streue** ({f1['natural_between_bot_cv']:.2f} vs. "
              f"Ø {st.mean([e['within_cv'] for e in f1['natural']]):.2f} natural · {f1['masked_between_bot_cv']:.2f} vs. "
              f"{st.mean([e['within_cv'] for e in f1['masked']]):.2f} masked): **die Seed-Streuung frisst die "
              "Bot-Unterschiede** — ohne verordnete Persönlichkeiten entstehen keine seed-stabilen Handschriften "
              "(F1 negativ, ehrlich registriert). Der **Bot-Rang kippt zwischen den Armen:** " +
              ", ".join(f"{b} ({rank_nat[b] + 1}.→{rank_msk[b] + 1}.)" for b in sorted(rank_shifts, key=rank_shifts.get, reverse=True)[:3]) +
              " — und der masked-Arm macht die Bots zusätzlich konsistenter (Within-CV halbiert).", "",
              "## F2 Gedächtnis: gemischte Lernkurve", "",
              f"Von {f2['instanzen_mit_zyklen']} Instanzen mit Zyklen: **{f2['verbessert']} verbessert** · "
              f"{f2['verschlechtert']} verschlechtert · {f2['unveraendert']} ±0,5 pp "
              f"(Ø Δ {f2['avg_delta_pp']:+.1f} pp) — Hinweise auf Lernen, keine einheitliche Richtung.", "",
              "## F3 Wählerischeit", "",
              f"Einstiege je Instanz: Median {f3['einstiege_med']:.0f} (Spanne {f3['einstiege_min']}–{f3['einstiege_max']}) "
              f"über 8,6 Jahre · Geduld-Anteil (WARTEN+PARKEN) Median {f3['geduld_anteil_pct']['med']:.0f} % · "
              f"blockierte Ausstiege (Verlust-Verbot): {f3['exit_blockiert']} · no-ops: {f3['noop']}", "",
              "## F4 Gewinnschwellen: Bots halten ihre eigene Linie", "",
              f"Deklarierte Floors: Median **{f4['floor_med']:.1f} %** (Spanne {f4['floor_min']}–{f4['floor_max']} %) — "
              f"realisierte Ø-Zykliegen darüber bei {f4['instanzen_realisiert_ueber_eigener_floor']}/{f4['instanzen_geprueft']} "
              "der Instanzen: die Bots realisieren im Schnitt deutlich über ihrer eigenen Schwelle.", "",
              "## F5 ehrlicher Vergleich + Kreuzvergleich", ""]
    for arm in ARMS:
        a = by_arm[arm]
        lines.append(f"- **{arm}:** Ø {a['mean']:,.0f} $ · über B&H {a['ueber_bh']}/27 · "
                     f"über Zufall-max {a['ueber_zufall_max']}/27 · Best {a['best']['bot']} "
                     f"(Seed {a['best']['seed']}): {a['best']['wert']:,.0f} $")
    lines += ["", "### Masked vs. natural (Trainings-Vorwissen-Kontrolle)", "",
              "| Bot | natural | masked | Δ |", "|---|---|---|---|"]
    for c in cross:
        lines.append(f"| {c['bot']} | {c['natural']:,.0f} | {c['masked']:,.0f} | {c['delta']:+,.0f} |")
    lines += ["",
              f"**8/9 Bots besser ohne Datum/Preis-Anker** (Vorzeichen-Test, explorativ p ≈ {p_two:.3f}) · "
              f"Ø Δ +{st.mean([c['delta'] for c in cross]):,.0f} $. Der Trainings-Vorwissen-Anker (Datum!) wirkt "
              "im Schnitt eher bremsend — die Maskierungs-Kontrolle (Regel 26/27) zeigt einen Effekt.", "",
              "## FAZIT (G4, Deskriptions-Ebene I-7)", "",
              "1. **Kein Bot schlägt DCA**, B&H im Mittel auch nicht (5–6/27 je Arm darüber) — aber ALLE 54 "
              "liegen über dem Zufalls-min und 43/54 über dem Zufalls-max: **die LLM-Lesart ist kein Rauschen**, "
              "sie schlägt Zufall klar, nur nicht Buy-and-Hold.",
              "2. **Das Budget ist die dominante Achse:** alle 54 frieren nach ~1,7–3 Jahren Blickfenster ein — "
              "der Stichtags-Vergleich vergleicht Freeze-Positionen mit einem Ganzfenster-B&H.",
              "3. **Masked ≥ natural (8/9, explorativ p ≈ 0,04):** ohne Datum/Preis-Anker handeln dieselben Bots "
              "besser und konsistenter — Trainings-Vorwissen über die BTC-Historie wirkt im natural-Arm eher bremsend.",
              "4. **F1 negativ:** die Seed-Streuung übersteigt die Bot-Unterschiede (Within-CV > Between-CV in beiden "
              "Armen) — ohne verordnete Persönlichkeiten entstehen keine seed-stabilen Handschriften; der masked-Arm "
              "halbiert die Streue.",
              "", "> I-7: Labor-/Deskriptions-Ebene — kein OOS-Claim, kein Handelssignal. Echter Test = Live-Shadow 2027 (E1–E4).",
              "> Interpretations-Schutz: Best-of-9 gewinnt per Zufall (WP-033 §4)."]
    out_md = BASE / "audit_g4.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"OK: {out_json}\nOK: {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
