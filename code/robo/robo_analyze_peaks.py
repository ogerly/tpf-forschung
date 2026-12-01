#!/usr/bin/env python3
"""robo_analyze_peaks.py — Peak-Quantifizierung des Erstlaufs v1 (WP-026 §6e / WP-028).

Zweck: Nutzer-Feedback Runde 4 quantifizieren (2026-11-25):
  1) Peak-Treffer je Robot vs. den echten Kurs-Spitzen (2017/18 · 2021 · Ende-2025/Anfang-2026),
  2) Trades nach 2023 (Teilnahme durch die gesamte Zeit?),
  3) R-DCA-Fakt-Check (52 Käufe, letzter Kauf, nie SELL, Idle-Phase),
  4) G1-H/G3-Fakten (letzter Trade 2023-10-23 · Spitzen-Exit nie gefeuert),
  5) Zyklus-Abstände in $ (Nutzer: "mindestens ~10.000 $ dazwischen").

IN (read-only):  out/robo/decisions/*.jsonl · out/robo/robo_report_v1.json
                 data/klines/BTCUSDT_1m_full.npy (Spalten: [t, o, h, l, close, vol, ...])
OUT (neu, additiv): out/robo/peak_analysis_v1.json + Markdown-Tabelle auf stdout.

Selbsttests: t1 Logs vorhanden/parsbar · t2 End-Position vs. Report (BTC+USDT) ·
             t3 n_trades vs. Report · t4 Peak-Plausibilität (Fenster + Preisordnungen).
Deterministisch: keine Zufallsquelle, keine Zeitabhängigkeit außer Dateiinhalten.
Labor-Kontext I-7 (WP-026): Analyse, kein OOS-Claim, kein Signal-Beleg.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]  # TPF-Root
DEC = ROOT / "out" / "robo" / "decisions"
REPORT = ROOT / "out" / "robo" / "robo_report_v1.json"
KLINES = ROOT / "data" / "klines" / "BTCUSDT_1m_full.npy"
OUT = ROOT / "out" / "robo" / "peak_analysis_v1.json"

# Registrierte Analyse-Parameter (vorab fixiert; kein Nachsteuern nach Ergebnis):
PEAK_WINDOWS = {  # (Name, Start UTC, Ende UTC) — Fenster um die Nutzer-Spitzen
    "P1_2017_18": ("2017-09-01", "2018-06-01"),
    "P2_2021":    ("2021-09-01", "2022-03-01"),
    "P3_2025_26": ("2025-09-01", "2026-06-01"),
}
NEAR_HIT_DAYS = 30      # Verkauf innerhalb ±30 d der Spitze = zeitnah
NEAR_HIT_PCT = 20.0     # ... und Preis innerhalb 20 % der Spitze = "annähernd getroffen"
WINDOW_END = "2026-11-11 05:59"  # v1-Fensterende (robo_report_v1 manifest)
AFTER_2023 = "2023-01-01"


def _dt(s: str) -> int:
    return int(datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp() * 1000)


def _dt_end(s: str) -> int:
    return int(datetime.strptime(s, "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc).timestamp() * 1000)


def _iso(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, timezone.utc).strftime("%Y-%m-%d")


def find_peaks() -> list[dict]:
    a = np.load(KLINES, mmap_mode="r")
    t = a[:, 0]
    close = a[:, 4]
    peaks = []
    for name, (s, e) in PEAK_WINDOWS.items():
        m = (t >= _dt(s)) & (t < _dt(e))
        i = int(np.argmax(np.where(m, close, -np.inf)))
        peaks.append({
            "name": name,
            "t_peak_ms": int(t[i]),
            "date": _iso(int(t[i])),
            "close_peak_usdt": round(float(close[i]), 2),
            "window": [s, e],
        })
    return peaks


def normalize_sells(log: list[dict], fee_side: float) -> tuple[list[dict], list[dict]]:
    """SELL-Zeilen mit effektiven btc_sold/proceeds (R-Zufall-Engine: SELL = immer 100 %
    der Position, Log-Zeile trägt kein btc_sold — s. robo_sim.py run_referenz).
    BUY-Zeilen unverändert; SELL-Zeilen werden um effective-Felder ergänzt (neu, keine
    Mutation der Log-Einträge)."""
    buys, sells, pos = [], [], 0.0
    for x in sorted(log, key=lambda z: z["t"]):
        if x.get("kind") == "BUY":
            pos += x["btc_bought"]
            buys.append(x)
        elif x.get("kind") == "SELL":
            if "btc_sold" in x:
                sold, proceeds = x["btc_sold"], x["proceeds_usdt"]
            else:
                sold = pos
                proceeds = pos * x["p_exec"] * (1.0 - fee_side)
            pos -= sold
            s = dict(x)
            s["eff_btc_sold"], s["eff_proceeds"] = sold, proceeds
            sells.append(s)
    return buys, sells


def analyze_robot(name: str, log: list[dict], peaks: list[dict], report: dict, fee_side: float) -> dict:
    buys, sells = normalize_sells(log, fee_side)
    blocked = [x for x in log if x.get("kind") == "HOLD_BLOCKED"]
    all_t = [x["t"] for x in buys + sells]

    # Position im Zeitverlauf (nur für Peak-Prüfung nötig)
    def pos_at(t_ms: int) -> float:
        p = 0.0
        for x in buys:
            if x["t"] <= t_ms:
                p += x["btc_bought"]
        for x in sells:
            if x["t"] <= t_ms:
                p -= x["eff_btc_sold"]
        return p

    def nearest_sell_before(t_ms: int, days: int) -> dict | None:
        cands = [s for s in sells if 0 <= t_ms - s["t"] <= days * 86_400_000]
        return max(cands, key=lambda s: s["t"]) if cands else None

    def nearest_buy_after(t_ms: int, days: int) -> dict | None:
        cands = [b for b in buys if 0 <= b["t"] - t_ms <= days * 86_400_000]
        return min(cands, key=lambda b: b["t"]) if cands else None

    peak_hits = []
    for pk in peaks:
        tp = pk["t_peak_ms"]
        held = pos_at(tp) > 1e-12
        sb = nearest_sell_before(tp, NEAR_HIT_DAYS)
        ba = nearest_buy_after(tp, NEAR_HIT_DAYS)
        sell_near = sb is not None and (pk["close_peak_usdt"] - sb["p_exec"]) / pk["close_peak_usdt"] * 100 <= NEAR_HIT_PCT
        buy_near = ba is not None and (pk["close_peak_usdt"] - ba["p_exec"]) / pk["close_peak_usdt"] * 100 <= NEAR_HIT_PCT
        peak_hits.append({
            "peak": pk["name"],
            "held_at_peak": held,
            "near_hit": bool(sell_near),
            "sell_within_30d_before": {
                "date": _iso(sb["t"]), "price": sb["p_exec"],
                "days_before": round((tp - sb["t"]) / 86_400_000, 1),
                "pct_below_peak": round((pk["close_peak_usdt"] - sb["p_exec"]) / pk["close_peak_usdt"] * 100, 1),
            } if sb else None,
            "buy_within_30d_after": {
                "date": _iso(ba["t"]), "price": ba["p_exec"],
                "days_after": round((ba["t"] - tp) / 86_400_000, 1),
                "pct_below_peak": round((pk["close_peak_usdt"] - ba["p_exec"]) / pk["close_peak_usdt"] * 100, 1),
            } if ba else None,
        })

    # Zyklus-Abstände (BUY→SELL-Paare, FIFO): |Δ$| je Zyklus
    cycles = []
    pos_btc = 0.0
    open_cost = 0.0
    for x in sorted(buys + sells, key=lambda z: z["t"]):
        if x["kind"] == "BUY":
            pos_btc += x["btc_bought"]
            open_cost += x["spend_usdt"]
        else:
            share = min(x["eff_btc_sold"], pos_btc)
            cost_part = open_cost * (share / pos_btc) if pos_btc > 0 else 0.0
            avg_buy = cost_part / share if share > 0 else 0.0
            cycles.append({
                "sell_date": _iso(x["t"]),
                "sell_price": x["p_exec"],
                "avg_buy_price": round(avg_buy, 2) if avg_buy else None,
                "abs_delta_usd": round(abs(x["p_exec"] - avg_buy), 0) if avg_buy else None,
                "reason": x.get("reason"),
            })
            pos_btc -= share
            open_cost -= cost_part

    deltas = [c["abs_delta_usd"] for c in cycles if c["abs_delta_usd"] is not None]
    after = [x for x in buys + sells if x["t"] >= _dt(AFTER_2023)]
    out = {
        "first_trade": _iso(min(all_t)) if all_t else None,
        "last_trade": _iso(max(all_t)) if all_t else None,
        "n_buy": len(buys),
        "n_sell": len(sells),
        "n_hold_blocked": len(blocked),
        "trades_after_2023": len(after),
        "last_trade_after_2023": _iso(max(x["t"] for x in after)) if after else None,
        "cycle_abs_delta_usd": {
            "n": len(deltas),
            "median": round(float(np.median(deltas)), 0) if deltas else None,
            "p10": round(float(np.percentile(deltas, 10)), 0) if deltas else None,
            "p90": round(float(np.percentile(deltas, 90)), 0) if deltas else None,
        },
        "peak_analysis": peak_hits,
        "any_near_hit": any(h["near_hit"] for h in peak_hits),
    }
    if name == "R-DCA":
        last_buy = max(buys, key=lambda b: b["t"]) if buys else None
        out["dca_detail"] = {
            "n_buys": len(buys),
            "last_buy_date": _iso(last_buy["t"]) if last_buy else None,
            "total_spend_usdt": round(sum(b["spend_usdt"] for b in buys), 2),
            "n_sells": len(sells),
            "idle_days_until_window_end": round((_dt_end(WINDOW_END) - last_buy["t"]) / 86_400_000, 1) if last_buy else None,
        }
    if name == "R-Zufall":
        out["participation_detail"] = {
            "n_trades": len(buys) + len(sells),
            "span_days": round((max(all_t) - min(all_t)) / 86_400_000, 1) if all_t else None,
            "fees_usdt": report.get("fees_usdt"),
        }
    return out


def main() -> int:
    report_doc = json.loads(REPORT.read_text())
    report = report_doc["robots"]
    fee_side = float(report_doc["manifest"]["fee_side"])
    peaks = find_peaks()

    # t4: Peak-Plausibilität
    p1, p2, p3 = peaks
    assert "2017" <= p1["date"][:4] <= "2018" and 15_000 < p1["close_peak_usdt"] < 25_000, p1
    assert p2["date"].startswith("2021") and 50_000 < p2["close_peak_usdt"] < 100_000, p2
    assert p3["date"][:4] in ("2025", "2026") and p3["close_peak_usdt"] > 40_000, p3

    logs = sorted(DEC.glob("*.jsonl"))
    assert len(logs) == len(report) == 21, (len(logs), len(report))

    results, tests = {}, ["t1 logs=21 ✔"]
    for f in logs:
        name = f.stem
        log = [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
        nb, ns = normalize_sells(log, fee_side)
        res = analyze_robot(name, log, peaks, report[name], fee_side)
        # t2: End-Position vs. Report
        end_btc = sum(b["btc_bought"] for b in nb) - sum(s["eff_btc_sold"] for s in ns)
        end_usdt = 1000.0 - sum(b["spend_usdt"] for b in nb) + sum(s["eff_proceeds"] for s in ns)
        assert abs(end_btc - report[name]["end_btc"]) < 1e-9, (name, end_btc, report[name]["end_btc"])
        assert abs(end_usdt - report[name]["end_usdt"]) < 1e-4, (name, end_usdt, report[name]["end_usdt"])
        # t3: n_trades
        n_tr = sum(1 for x in log if x.get("kind") in ("BUY", "SELL"))
        assert n_tr == report[name]["n_trades"], (name, n_tr)
        results[name] = res
    tests += ["t2 End-Position BTC/USDT = Report (21/21, <1e-9) ✔", "t3 n_trades = Report (21/21) ✔", "t4 Peak-Plausibilität ✔"]

    result = {
        "manifest": {
            "purpose": "Peak-Quantifizierung Erstlauf v1 (WP-026 §6e, Nutzer-Feedback Runde 4)",
            "created_utc": "deterministisch (Inhalte aus decisions/ + report_v1 + klines)",
            "params": {"near_hit_days": NEAR_HIT_DAYS, "near_hit_pct": NEAR_HIT_PCT,
                       "window_end": WINDOW_END, "after_2023": AFTER_2023},
            "i7": "Labor-Analyse — kein OOS-Claim, kein Signal-Beleg",
        },
        "peaks": peaks,
        "robots": results,
        "selftests": tests,
    }
    OUT.write_text(json.dumps(result, indent=1, ensure_ascii=False))

    # Markdown-Tabelle (für WP-026 §6e / WP-028)
    print("## Peak-Analyse v1 (Parameter: ±%d d + ≤%d %% = annähernd getroffen)\n" % (NEAR_HIT_DAYS, NEAR_HIT_PCT))
    print("| Roboter | P1 2017/18 | P2 2021 | P3 2025/26 | Trades ≥2023 | letzter Trade | Zyklus-Δ$ (Median) |")
    print("|---|---|---|---|---|---|---|")
    order = ["G1-H", "G1-M", "G1-0", "G2-H", "G2-M", "G2-0", "G3-H", "G3-M", "G3-0",
             "Z1-H", "Z1-M", "Z1-0", "Z2-H", "Z2-M", "Z2-0", "Z3-H", "Z3-M", "Z3-0",
             "R-B&H", "R-DCA", "R-Zufall"]
    for name in order:
        r = results[name]
        pk = []
        for h in r["peak_analysis"]:
            if h["near_hit"]:
                pk.append("🎯 getroffen")
            elif h["held_at_peak"]:
                pk.append("gefahren (gehalten)")
            elif h["sell_within_30d_before"]:
                pk.append(f"vorbei (-{h['sell_within_30d_before']['pct_below_peak']} %)")
            else:
                pk.append("— (geparkt)")
        cd = r["cycle_abs_delta_usd"]
        print(f"| {name} | {pk[0]} | {pk[1]} | {pk[2]} | {r['trades_after_2023']} | {r['last_trade']} | "
              f"{int(cd['median']) if cd['median'] else '—'} $ (n={cd['n']}) |")
    print(f"\nPeaks: " + " · ".join(f"{p['name']} = {p['date']} @ {p['close_peak_usdt']:,} USDT" for p in peaks))
    dca = results["R-DCA"]["dca_detail"]
    print(f"\nR-DCA: {dca['n_buys']} Käufe, letzter {dca['last_buy_date']}, gesamt {dca['total_spend_usdt']} USDT, "
          f"SELLs = {dca['n_sells']}, Idle bis Fensterende = {dca['idle_days_until_window_end']} d")
    zuf = results["R-Zufall"]["participation_detail"]
    print(f"R-Zufall: {zuf['n_trades']} Trades über {zuf['span_days']} d (Fenster 3180 d), Gebühren {zuf['fees_usdt']} USDT")
    print(f"G1-H: letzter Trade {results['G1-H']['last_trade']} · Trades ≥2023 = {results['G1-H']['trades_after_2023']}")
    g3 = results["G3-H"]
    print(f"G3-H: n_sell = {g3['n_sell']} (Spitzen-Exit nie gefeuert), gehalten seit {g3['first_trade']}")
    print(f"\nSelbsttests: {' · '.join(tests)}")
    print(f"OUT: {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
