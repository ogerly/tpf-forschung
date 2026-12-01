#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
robo_v6_frei.py — v6-FREI: „Freie Bots mit Gedächtnis — die Maschinen entscheiden,
der Mensch auditiert" (WP-033 v2; G1'-GO 2026-11-27; G2-Umbau auf v5c-Infra).

NUTZER-ENTSCHEIDUNGEN G1' (registriert WP-033 §8, 2026-11-27):
  D-V6-2  Tagebuch = eigene Entscheidungen + Ausgänge + Freitext-Selbstreflexion (beides).
  D-V6-4  Maskierungs-Arm ZUSÄTZLICH zum natürlichen Arm (natural + masked).
  D-V6-6  Seeds ≥ 3 (Budget-Grenze beachten) → Default 3 Seed-Runden.
  D-V6-7  Re-Entry nach Gewinn-Verkauf SOFORT erlaubt — nur Call-Budget als Grenze
          (v5c-Deckel 19a gestrichen; Account.cap bleibt ungenutzt).

DESIGN (WP-033 §3, §5 — falsifizierbar präregistriert):
  V6-1 BOTS:      9 Bots F1…F9, IDENTISCHES Setup (qwen/qwen3.8-27b lokal, LM Studio,
                  Modell-Defaults — KEINE Temperatur-Varianten, KEINE verordneten
                  Unterschiede, KEINE Rollen). $1.000 Start · Gebühr 0,4 % RT
                  (0,002 je Seite) · Ausführung nächste 1m-Close nach der Entscheidung
                  (kausal D-4) · Long-only · volle USDT je Kauf.
  V6-2 GEDÄCHTNIS: persistentes Tagebuch je Bot-Instanz: eigene Entscheidungen +
                  kausal ergänzte Ausgänge (Engine) + kurze Selbstreflexion (Bot,
                  Freitext-Note je Entscheidung). Renderung hart trunkiert:
                  letzte 10 Einträge wörtlich + Laufbilanz aggregiert.
  V6-3 INPUT:     (a) 12h-Lesart m4-v1.0 kausal (Bein D-53, Restweg amp, Restdauer dur)
                  wie v5c. (b) NEU Langfrist-Sicht bis t, hart trunkiert, kausal:
                  ATH-Distanz (gegen kumulatives 1m-Max ≤ t), Drawdown (365d),
                  30d-/7d-Änderung, Lage im 30-Tage-Feld. Schließt die Feature-Lücke
                  „es war schon doppelt so hoch" (WP-032 §5.2).
  V6-4 MASKIERUNG: Arm „natural" = produktreal (Datum + absolute Preise). Arm
                  „masked" = normalisiert OHNE Datum und OHNE Preis-Achse (Selbsttest
                  erzwingt: kein Datums-Muster, keine 4+stelligen Zahlen im Prompt).
                  Trennt Verhalten-aus-Zustand vs. Trainings-Vorwissen (qwen kennt
                  die BTC-Historie aus dem Training; Regel 26/27).
  V6-5 SELBSTWAHL: kein fester Takt — der Bot nennt next_check_hours je Entscheidung
                  (Engine-Klemme 1…720 h, Infrastruktur, keine Handelsregel). Erster
                  Blick = Fensterstart. Obergrenze = Call-Budget 170 je Bot/Lauf
                  (= 1,5 × 113 v5c-Basiscalls, aufgerundet). INVALID zählt gegen das
                  Budget; kein stiller Fallback (V5C-3-Erbe): gescheiterte Calls nach
                  ≤ 4 Retries = Entscheidung INVALID → nie ausgeführt, Engine weckt
                  die Instanz transparent +24 h erneut. Instanz mit > 30 % INVALID
                  nach ≥ 27 eigenen Calls wird eingefroren (sichtbar im Report) —
                  der Lauf läuft weiter.
  V6-6 RAUM:      WARTEN · EINSTIEG · PARKEN · AUSSTIEG (frei, nur die oberste Regel).
                  Falsche Verben zur Position = no-op (geloggt). AUSSTIEG unterhalb
                  Break-even wird von der Engine BLOCKIERT (Verlust-Verbot = OBERSTE
                  Regel, Nutzer-Override 19b): Position bleibt, Blockade geloggt.
                  „Wie deutlich" der Gewinn sein muss = Entscheidung des Bots
                  (profit_floor_pct wird abgefragt und GEMESSEN, F4 — nicht erzwungen).
  V6-7 MOMENTE:   = selbstgewählte Weckzeitpunkte (D-V6-5). Anker/Budget-Referenz =
                  113 v5c-Basiscalls. Fenster + Stichtag identisch v5c: S_total-Kanonik
                  2018-03-11 → 2026-11-11; Stichtag = Fensterende; offene Positionen
                  werden zum Schlusskurs bewertet (§3.6).
  V6-8 SEEDS:     je Instanz EINdeutiger Seed = seed_runde × 100 + Bot-Index
                  (103, 203, … 903). Begründung: identischer Prompt + identischer Seed
                  wäre degeneriert (identischer Pfad). Pfad-Diversität setzt Sampling-
                  Temperatur > 0 im LM-Studio-Modell-Default voraus; Temp 0 →
                  degenerierte Seed-Null (registriert als mögliches Ergebnis, F1).
                  Engine-Parameter: temperature NICHT gesetzt (Modell-Default),
                  thinking disabled (F-9-Disziplin, identisch für alle), max_tokens
                  16.384, seed je Instanz.
  V6-9 AUDIT:     kein Turnier (§4): je Instanz Endkapital am Stichtag (davon
                  realisiert / gebunden + Unter-Wasser-Flag), Zeit im Markt, Gewinn
                  je Trade, Gebührensumme, INVALID-Rate, Selbst-Wiedersehen (Calls +
                  ø next_check), Aktions-Mix, deklarierte Gewinnschwellen (F4),
                  Lernkurve (erstes vs. letztes Drittel der Zyklen, F2). Maßstab:
                  B&H (8.417 $ korr.) · DCA · Zufalls-Band (9 Walker je Seed-Runde,
                  Gebühren-Tod) · Seed-Streuung. Best-of-9 gewinnt per Zufall — ein
                  „Bester" zählt nur gegen Baseline/Null (Interpretations-Schutz).

NO-GO (WP-033 §7): I-7 · D-53 · kein stiller Fallback · Zahlen bleiben Zahlen ·
D-21/D-45a: Labor-/Deskriptions-Ebene, kein OOS-Edge-Claim (echter Test = E1–E4 2027) ·
kein Finanz-Rat-Frame · D-5 (lokal).

LM: LM_BASE env (Default http://127.0.0.1:1234 — WSL-Gateway; localhost allein
funktioniert von WSL nicht, WP-033-Kette 2026-11-27) + LM_MODEL env.

OUT: out/robo/v6_frei/{arm}/s{runde}/{bot}/run.json + calls/c{nnnn}_{t}.json
     + out/robo/v6_frei/report_{arm}.json + summary_{arm}.md
     (--smoke schreibt NIE in kanonische Verzeichnisse — F-8-Lektion —
      sondern v6_frei_{arm}_smoke/)

Nutzung (Venv WORKING/TOOLS/.venv):
  robo_v6_frei.py --selftest [--market]          # Selbsttests (G2)
  robo_v6_frei.py --probe                        # LM Studio + Mini-Entscheidung
  robo_v6_frei.py --arm natural --seeds 1,2,3    # gezählter Lauf (Stunden, lokal)
  robo_v6_frei.py --arm both    --seeds 1,2,3
  robo_v6_frei.py --smoke --arm natural --seeds 1 --bots F1,F2 --limit-days 400 --limit-calls 4
  robo_v6_frei.py --report-only --arm natural    # Report aus run.json rebuilding
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.request

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TPF_ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(TPF_ROOT, "WORKING", "TOOLS"))
sys.path.insert(0, os.path.join(TPF_ROOT, "WORKING", "TOOLS", "phase_d"))

from robo_sim import (  # noqa: E402
    Market, Account, fmt_utc, START_USDT, SEED,
)
from robo_v3 import build_signal, FEE_SIDE_V3  # noqa: E402
from robo_sim import run_referenz  # noqa: E402  (R-B&H, R-DCA Baselines)
import phase_d_modeling as pdm  # noqa: E402

LM_BASE = os.environ.get("LM_BASE", "http://127.0.0.1:1234")
LM_URL = LM_BASE.rstrip("/") + "/v1/chat/completions"
MODEL = os.environ.get("LM_MODEL", "qwen/qwen3.8-27b")
MAX_TOKENS = 16_384          # F-9/D-6: reasoning_tokens zählen in max_tokens
MAX_RETRIES = 4              # ≤ 4 Retries (V5C-3-Erbe)
THINKING_DISABLED = {"type": "disabled"}   # F-9-Disziplin, identisch für alle Bots

BOTS = tuple(f"F{i}" for i in range(1, 10))  # 9 freie Bots, identisches Setup
SEED_ROUNDS = (1, 2, 3)                      # D-V6-6: ≥ 3
BUDGET_CALLS = 170                           # 1,5 × 113 v5c-Basiscalls, aufgerundet
NEXT_CHECK_MIN_H = 1                         # Engine-Klemme (Infrastruktur)
NEXT_CHECK_MAX_H = 720                       # 30 Tage
INVALID_REWAKE_H = 24                        # transparenter Ersatzweckrhythmus
DIARY_VERBATIM = 10                          # hart trunkiert (V6-2)
NOTE_MAX_CHARS = 300
INVALID_FREEZE_RATE = 0.30                   # > 30 % nach ≥ 27 Calls → Instanz-Freeze
INVALID_FREEZE_MIN_CALLS = 27
H_MS = 3_600_000
DAY_MS = 86_400_000

OUT_BASE = os.path.join(TPF_ROOT, "out", "robo")

# ---------------------------------------------------------------- Registrierte Prompt-Bausteine
SYSTEM = (
    "Du bist EINS von 9 autonomen Handels-Bots (BTC/USDT, Long-only) über einen langen "
    "Zeitraum. Alle 9 starten IDENTISCH: 1.000 USDT, Gebühr 0,4 % Round-Trip, Kauf mit "
    "vollen USDT, Ausführung zur nächsten Kursstellung nach deiner Entscheidung. Es gibt "
    "KEINE vorgeschriebenen Schwellen, Rollen oder Persönlichkeiten — wie du handelst, "
    "entscheidest DU allein; deine Art zu handeln entsteht aus deinen eigenen "
    "Entscheidungen und ihrem Ausgang (dein Tagebuch).\n\n"
    "OBERSTE REGEL (von der Engine erzwungen): Verkaufe NIE mit Verlust. Ausstieg nur bei "
    "deutlichem Gewinn, der die Gebühren (0,4 % Round-Trip) klar übersteigt. WIE deutlich, "
    "legst DU fest — deine Gewinnschwelle ist Teil deiner Handschrift und wird mitgemessen.\n\n"
    "Du entscheidest selbst, wann du wieder hinsiehst: nenne je Antwort next_check_hours. "
    "Dein Call-Budget: 170 Blicke für den ganzen Zeitraum — ist es leer, wirst du "
    "eingefroren. Gescheiterte Antworten (INVALID) zählen gegen dein Budget.\n\n"
    "Kein Wettbewerb: Am Ende zählt, wer am Stichtag das meiste Kapital hat und wo die "
    "Gains und Margen am besten sind. Ein Fehleinstieg kostet keinen Verlust (Verlust-"
    "Verbot), aber gebundenes Kapital und Zeit im Markt.\n\n"
    "ANTWORT (STRENG, reines JSON, kein Markdown):\n"
    '{"action": "WARTEN|EINSTIEG|PARKEN|AUSSTIEG", '
    '"note": "max 25 Wörter Selbstreflexion für dein Tagebuch (was lernst du aus deinem letzten Ausgang?)", '
    '"next_check_hours": <Ganzzahl 1-720>, '
    '"profit_floor_pct": <deine aktuelle Mindest-Gewinnschwelle für den Ausstieg in %, Zahl>}\n'
    "Bedeutung: außerhalb des Markts → WARTEN (nichts tun) oder EINSTIEG (kaufen). "
    "im Markt → PARKEN (Position halten) oder AUSSTIEG (verkaufen)."
)

ACTION_MAP = {
    "WARTEN": "WARTEN", "WAIT": "WARTEN",
    "EINSTIEG": "EINSTIEG", "KAUFEN": "EINSTIEG", "KAUF": "EINSTIEG", "BUY": "EINSTIEG",
    "PARKEN": "PARKEN", "HALTEN": "PARKEN", "HOLD": "PARKEN", "PARK": "PARKEN",
    "AUSSTIEG": "AUSSTIEG", "VERKAUFEN": "AUSSTIEG", "VERKAUF": "AUSSTIEG", "SELL": "AUSSTIEG",
}

# ---------------------------------------------------------------- Zahl-/Text-Helfer
def de(x: float, nd: int = 1) -> str:
    """Dezimalkomma (Prompt-Sprache Deutsch)."""
    return f"{x:.{nd}f}".replace(".", ",")

def usdt(x: float) -> str:
    """Absoluter USDT-Betrag, deutsch formatiert (nur Arm natural)."""
    return f"{x:,.0f}".replace(",", ".")

def days_capped(days: float) -> str:
    """Hart trunkierte Tagesangabe (Maskierungs-Sicherheit: ≤ 3 Ziffern)."""
    if not np.isfinite(days):
        return "—"
    if days > 999:
        return ">999 Tage"
    return f"{de(days, 0)} Tage"

def parse_bot_reply(text: str) -> dict:
    """V6-Antwort: action (Synonyme), note, next_check_hours (gekippt 1…720),
    profit_floor_pct (optional). Wirft bei Struktur-Fehlern (→ Retry)."""
    t = text.strip()
    if t.startswith("```"):
        t = t.strip("`")
        if t.lower().startswith("json"):
            t = t[4:]
    s, e = t.find("{"), t.rfind("}")
    if s == -1 or e <= s:
        raise ValueError(f"kein JSON in Antwort: {text[:200]!r}")
    obj = json.loads(t[s:e + 1])
    a_raw = str(obj.get("action", "")).strip().upper()
    a = ACTION_MAP.get(a_raw)
    if a is None:
        raise ValueError(f"unbekannte action: {a_raw!r}")
    nc = obj.get("next_check_hours", obj.get("next_check", obj.get("next_check_h")))
    if nc is None:
        raise ValueError("next_check_hours fehlt")
    nc = int(round(float(nc)))
    nc = max(NEXT_CHECK_MIN_H, min(NEXT_CHECK_MAX_H, nc))
    note = str(obj.get("note", ""))[:NOTE_MAX_CHARS]
    floor = obj.get("profit_floor_pct")
    floor = float(floor) if floor is not None else None
    return {"action": a, "note": note, "next_check_hours": nc, "profit_floor_pct": floor}


def llm_call(system: str, user: str, seed: int, timeout: int = 180) -> str:
    """Ein Call: temperature NICHT gesetzt (LM-Studio-Modell-Default, V6-8),
    thinking disabled (F-9), seed je Instanz (V6-8)."""
    body = json.dumps({"model": MODEL,
                       "messages": [{"role": "system", "content": system},
                                    {"role": "user", "content": user}],
                       "max_tokens": MAX_TOKENS,
                       "seed": seed,
                       "thinking": THINKING_DISABLED}).encode("utf-8")
    req = urllib.request.Request(LM_URL, data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read().decode("utf-8"))
    ch = data["choices"][0]
    content = ch["message"].get("content") or ""
    if not content.strip():
        raise ValueError(f"leere Antwort (finish_reason={ch.get('finish_reason')}, "
                         f"usage={data.get('usage', {})})")
    return content


def llm_decide(system: str, user: str, seed: int):
    """≤ MAX_RETRIES Versuche. Returns (reply|None, raw|None, err|None, attempts).
    reply=None ⇒ INVALID (zählt gegen Budget, nie stiller Fallback)."""
    raw, err, attempts = None, None, 0
    for attempt in range(1, MAX_RETRIES + 1):
        attempts = attempt
        try:
            raw = llm_call(system, user, seed)
            reply = parse_bot_reply(raw)
            return reply, raw, None, attempts
        except Exception as ex:
            err = str(ex)
            raw = None
    return None, raw, err, attempts


# ---------------------------------------------------------------- Kausale Zustands-Felder (V6-3)
def model_state_at(sig, t: int) -> dict:
    """12h-Lesart (m4-v1.0 kausal D-53): letzte 12h-Zeile mit Wissenszeit ≤ t."""
    T12, tt12, dirb, amp, dur = sig
    j = int(np.searchsorted(tt12, t, side="right")) - 1
    if j < 0:
        return {"bein": "—", "amp_pct": None, "dur_days": None}
    d_min = float(dur[j]) if np.isfinite(dur[j]) else None
    return {"bein": ("aufwärts" if dirb[j] == 1.0 else "abwärts"),
            "amp_pct": round(float(amp[j]) * 100, 3) if np.isfinite(amp[j]) else None,
            "dur_days": (round(d_min / 1440.0, 1) if d_min is not None else None)}


class LongView:
    """Langfrist-Sicht bis t (V6-3b): kausal, hart trunkiert, rein relativ.
    ath: kumulatives Max der 1m-Closes (ath_dist ≤ 0 per Konstruktion — p_ref ist
    selbst ein Close ≤ t). 365d/30d/7d aus kausal bekannten 1d-Closes."""

    def __init__(self, mk: Market):
        self.mk = mk
        self.ath_cum = np.maximum.accumulate(mk.c1)      # 1m-Close-Kumulativ-Max
        self.exec_t = mk.exec_t
        self.dt1d = pdm.DT_MS["1d"]
        self.tt1d = (mk.T1d + self.dt1d).astype(np.int64)

    def at(self, t: int) -> dict:
        mk = self.mk
        j = int(np.searchsorted(self.exec_t, t, side="right")) - 1   # letzter bekannter 1m-Close
        p = float(mk.c1[max(j, 0)])
        ath = float(self.ath_cum[max(j, 0)])
        k = int(np.searchsorted(self.tt1d, t, side="right")) - 1      # letzter bekannter 1d-Close
        if k < 0:
            return {"p_ref": p, "ath_pct": 0.0, "dd365_pct": 0.0,
                    "d30_pct": 0.0, "d7_pct": 0.0, "pos30_pct": 50.0}
        win = mk.C1d[max(0, k - 364):k + 1].astype(np.float64)        # 365d-Fenster (inkl. aktuellem)
        peak365 = float(win.max())
        c30 = mk.C1d[max(0, k - 29):k + 1].astype(np.float64)
        lo30, hi30 = float(c30.min()), float(c30.max())
        d30_ref = float(mk.C1d[max(0, k - 30)])
        d7_ref = float(mk.C1d[max(0, k - 7)])
        return {"p_ref": p,
                "ath_pct": round((p / ath - 1.0) * 100, 1),
                "dd365_pct": round((p / peak365 - 1.0) * 100, 1),
                "d30_pct": round((p / d30_ref - 1.0) * 100, 1),
                "d7_pct": round((p / d7_ref - 1.0) * 100, 1),
                "pos30_pct": round((p - lo30) / (hi30 - lo30) * 100, 1)
                if hi30 > lo30 else 50.0}


# ---------------------------------------------------------------- Prompt (V6-4)
def render_lesart(ms: dict) -> str:
    amp = f"Restweg {de(ms['amp_pct'], 3)} %" if ms["amp_pct"] is not None else "Restweg —"
    dur = f"Restdauer {days_capped(ms['dur_days'])}" if ms["dur_days"] is not None else "Restdauer —"
    return f"Bein {ms['bein']} · {amp} · {dur}"

def render_langfrei(lt: dict, arm: str) -> str:
    base = (f"ATH-Distanz {de(lt['ath_pct'])} % · Drawdown (365d) {de(lt['dd365_pct'])} % · "
            f"30-Tage {de(lt['d30_pct'])} % · 7-Tage {de(lt['d7_pct'])} % · "
            f"Lage im 30-Tage-Feld: {de(lt['pos30_pct'], 0)} % (0=Unterkante, 100=Oberkante, "
            f">100 = Ausbruch darüber, <0 = Abbruch darunter)")
    if arm == "natural":
        return f"Langfrist-Sicht (bis hier, kausal, hart trunkiert): {base}"
    return f"Langfrist-Sicht (bis hier, normalisiert — Datum/Preis verborgen, hart trunkiert): {base}"

def render_status(arm: str, acc: Account, st: dict, p_ref: float) -> str:
    in_mkt = acc.btc > 0
    blocked = st.get("blocked_exit", False)
    blk = " · letzter AUSSTIEG blockiert (Verlust-Verbot) — Position bleibt" if blocked else ""
    if in_mkt:
        net = (acc.btc * p_ref * (1.0 - acc.fee) / acc.cost_basis - 1.0) * 100.0
        days = ((st["_now"] - st["entry_t"]) / DAY_MS) if st.get("entry_t") else 0.0
        if arm == "natural":
            return (f"im Markt · Einstieg {usdt(st['entry'])} USDT (vor {days_capped(days)}) · "
                    f"Position {de(net, 1)} % netto (nach Gebühr){blk}")
        return f"im Markt · Position {de(net, 1)} % netto über Break-even · Einstiegs-Niveau verborgen{blk}"
    if arm == "natural":
        return f"geparkt (USDT) · Bereit {usdt(acc.usdt)} USDT{blk}"
    return f"geparkt (USDT) · kein BTC-Bestand{blk}"

def render_kapital(arm: str, acc: Account, p_ref: float) -> str:
    val = acc.value_usdt(p_ref)
    n = acc.n_trades
    if arm == "natural":
        bound = acc.btc * p_ref
        return (f"{usdt(val)} USDT ({de((val / START_USDT - 1) * 100, 1)} %) · "
                f"gebunden {usdt(bound)} USDT · Trades {n} · "
                f"Gebühren bisher {de(acc.fees_paid_usdt, 2)} USDT")
    bound_share = (acc.btc * p_ref / val * 100.0) if val > 0 else 0.0
    return (f"{de((val / START_USDT - 1) * 100, 1)} % über Start · "
            f"gebundener Anteil {de(bound_share, 0)} % · Trades {n} · "
            f"Gebühren {de(acc.fees_paid_usdt / START_USDT * 100, 1)} % des Startkapitals")

def render_diary(diary: list[dict], arm: str) -> str:
    """V6-2: letzte DIARY_VERBATIM Einträge wörtlich + Laufbilanz aggregiert."""
    if not diary:
        return "Dein Tagebuch: (noch leer — deine Entscheidungen und ihre Ausgänge sammeln sich hier)"
    lines = []
    for e in diary[-DIARY_VERBATIM:]:
        aus = f" → {e['outcome']}" if e.get("outcome") else ""
        price = f" @ {usdt(e['p_exec'])} USDT" if (arm == "natural" and e.get("p_exec")) else ""
        note = f" · Notiz: „{e['note']}“" if e.get("note") else ""
        lines.append(f" #{e['i']} {e['action']}{price}{aus}{note}")
    exits = [e for e in diary if e["action"] == "AUSSTIEG" and e.get("realized_pct") is not None]
    aggr = f"… ({max(0, len(diary) - DIARY_VERBATIM)} ältere Einträge aggregiert) " if len(diary) > DIARY_VERBATIM else ""
    if exits:
        pcts = [e["realized_pct"] for e in exits]
        wins = sum(1 for x in pcts if x > 0)
        aggr += (f"Laufbilanz: {len(exits)} Ausstiege (alle gewinnrealisiert: {wins}/{len(pcts)}) · "
                 f"Ø Zyklus {de(sum(pcts) / len(pcts), 1)} % · best {de(max(pcts), 1)} % · "
                 f"letzte: {', '.join(de(x, 1) + ' %' for x in pcts[-3:])}")
    else:
        aggr += "Laufbilanz: noch kein Ausstieg realisiert"
    return "Dein Tagebuch (Ausgänge ergänzt die Engine; du schreibst die Notizen):\n" + \
        "\n".join(lines) + "\n " + aggr

def build_user_prompt(arm: str, bot: str, t_now: int, p_ref: float, ms: dict, lt: dict,
                      acc: Account, st: dict, diary: list[dict]) -> str:
    if arm == "natural":
        moment = f"Moment: {fmt_utc(t_now)} UTC · letzter Kurs: {usdt(p_ref)} USDT"
    else:
        moment = "Moment: (Zeit und Kurs-Niveau absichtlich VERHIDDEN — Maskierungs-Kontrolle)"
    return (
        f"DU BIST: {bot}\n"
        f"{moment}\n"
        f"Modell-Lesart (12h, m4-v1.0, kausal): {render_lesart(ms)}\n"
        f"{render_langfrei(lt, arm)}\n"
        f"Dein Status: {render_status(arm, acc, st, p_ref)}\n"
        f"Dein Kapital: {render_kapital(arm, acc, p_ref)}\n"
        f"{render_diary(diary, arm)}\n"
        "→ Deine Entscheidung und dein next_check_hours (JSON)."
    )

MASK_FORBIDDEN = (re.compile(r"\d{4}-\d{2}"), re.compile(r"\d{4,}"))

def masked_prompt_is_clean(user: str) -> bool:
    """V6-4-Selbsttest: kein Datum, keine 4+stellige Zahl im Maskierungs-Prompt."""
    return all(rx.search(user) is None for rx in MASK_FORBIDDEN)


# ---------------------------------------------------------------- Ausführung (V6-6/V6-7)
def apply_action(acc: Account, st: dict, action: str, p_exec: float, t_dec: int,
                 note: str) -> tuple[str | None, str | None, dict | None]:
    """Engine erzwingt: Verlust-Verbot (oberste Regel), Gebühren, Long-only.
    Returns (executed|None, blocked|None, extra). Kein Deckel — Re-Entry sofort
    erlaubt (D-V6-7); acc.cap bleibt ungenutzt (19a gestrichen)."""
    in_mkt = acc.btc > 0
    if action == "EINSTIEG" and not in_mkt and acc.usdt > 0:
        if acc.buy("FULL", p_exec, t_dec, f"v6: {note}" if note else "v6: EINSTIEG", None,
                   forced_full=True):
            st["pos"] = "im Markt"
            st["entry"] = p_exec
            st["entry_t"] = t_dec
            st["blocked_exit"] = False
            return "EINSTIEG", None, None
        return None, None, None
    if action == "AUSSTIEG" and in_mkt:
        if acc.never_loss_ok(p_exec):
            cost = acc.cost_basis
            profit = acc.sell(p_exec, t_dec, f"v6: {note}" if note else "v6: AUSSTIEG")
            st["pos"] = "geparkt"
            st["entry"] = None
            st["entry_t"] = None
            st["blocked_exit"] = False
            extra = {"realized_pct": round(profit / cost * 100.0, 2) if cost > 0 else 0.0,
                     "cycle_profit_usdt": round(profit, 4)}
            return "AUSSTIEG", None, extra
        st["blocked_exit"] = True      # Verlust-Verbot: Position bleibt (transparent geloggt)
        return None, "verlust-verbot", None
    if action == "PARKEN" and in_mkt:
        return "PARKEN", None, None    # Halten = Entscheidung steht (kein Trade)
    if action == "WARTEN" and not in_mkt:
        return "WARTEN", None, None    # draußen bleiben = Entscheidung steht (kein Trade)
    return None, None, None            # falsches Verb zur Position = no-op (geloggt)


def annotate_last_entry(diary: list[dict], open_idx: int | None, t_now: int, p_ref: float,
                        last_p: float | None, acc: Account) -> None:
    """Kausale Ausgangs-Annotation (V6-2): Engine ergänzt, was seit dem letzten Blick
    passiert ist — offene Einstiege mit aktuellem netto-Stand, WARTEN/PARKEN mit der
    Kursentwicklung bis zum nächsten Blick."""
    if not diary:
        return
    e = diary[-1]
    if open_idx is not None and e["i"] == open_idx and acc.btc > 0:
        net = (acc.btc * p_ref * (1.0 - acc.fee) / acc.cost_basis - 1.0) * 100.0
        e["outcome"] = f"offen: {de(net, 1)} % netto seit Einstieg"
    elif e["action"] in ("WARTEN", "PARKEN") and last_p:
        chg = (p_ref / last_p - 1.0) * 100.0
        e["outcome"] = f"danach bis zum nächsten Blick: {de(chg, 1)} %"


def link_exit_to_entry(diary: list[dict], open_idx: int | None, t_exit: int,
                       realized_pct: float) -> None:
    """Nach AUSSTIEG: passenden EINSTIEG-Eintrag mit realisiertem Ausgang schließen."""
    if open_idx is None:
        return
    e = next((x for x in diary if x["i"] == open_idx), None)
    if e is not None and e.get("t") is not None:
        days = (t_exit - e["t"]) / DAY_MS
        tg = de(days, 0) if 0 < days <= 999 else ">999"
        e["outcome"] = f"→ AUSSTIEG: {de(realized_pct, 1)} % netto in {tg} Tagen"


# ---------------------------------------------------------------- Instanz-Lauf (V6-5)
def run_instance(mk: Market, sig, lv: LongView, bot: str, seed: int, arm: str,
                 fee_side: float, t_hi: int, out_dir: str, budget: int = BUDGET_CALLS,
                 limit_calls: int = 0, llm_fn=llm_decide, verbose: bool = True) -> dict:
    """Eine Bot-Instanz (Bot × Seed × Arm) über das ganze Fenster. Selbstwahl des
    Wiedersehens (D-V6-5); INVALID zählt gegen das Budget; kein stiller Fallback."""
    calls_dir = os.path.join(out_dir, "calls")
    os.makedirs(calls_dir, exist_ok=True)
    t0 = mk.t0
    acc = Account(f"{bot}", fee_side)
    st = {"pos": "geparkt", "entry": None, "entry_t": None, "blocked_exit": False}
    diary: list[dict] = []
    open_idx = None
    last_p = None
    t = int(t0)
    calls = invalid = blocked_n = noop_n = 0
    actions = {"WARTEN": 0, "EINSTIEG": 0, "PARKEN": 0, "AUSSTIEG": 0}
    floors: list[float] = []
    next_checks: list[int] = []
    frozen = ""
    p_end = float(mk.c1[min(int(np.searchsorted(mk.exec_t, t_hi, side="right")),
                            len(mk.c1) - 1)])
    while t <= t_hi:
        if calls >= budget or (limit_calls and calls >= limit_calls):
            frozen = "budget" if calls >= budget else "limit"
            break
        t_dec = t
        lt = lv.at(t)
        p_ref = lt["p_ref"]
        annotate_last_entry(diary, open_idx, t, p_ref, last_p, acc)
        st["_now"] = t
        ms = model_state_at(sig, t)
        user = build_user_prompt(arm, bot, t, p_ref, ms, lt, acc, st, diary)
        reply, raw, err, attempts = llm_fn(SYSTEM, user, seed)
        calls += 1
        call_log = {"n": calls, "t": t_dec, "utc": fmt_utc(t_dec), "arm": arm, "bot": bot,
                    "seed": seed, "p_ref": round(p_ref, 2), "user_prompt": user,
                    "raw": (raw or "")[:1500], "error": err, "attempts": attempts}
        if reply is None:
            invalid += 1
            call_log["invalid"] = True
            diary.append({"i": calls, "t": t, "action": "INVALID", "executed": False,
                          "note": "", "p_exec": None, "outcome": f"INVALID: {(err or '')[:120]}"})
            last_p = p_ref
            t += INVALID_REWAKE_H * H_MS            # transparenter Ersatzweckrhythmus
            if calls >= INVALID_FREEZE_MIN_CALLS and invalid / calls > INVALID_FREEZE_RATE:
                frozen = "invalid"
                break
        else:
            a = reply["action"]
            exec_i = int(np.searchsorted(mk.exec_t, t, side="right"))
            p_exec = float(mk.c1[min(exec_i, len(mk.c1) - 1)])
            executed, blocked, extra = apply_action(acc, st, a, p_exec, t, reply["note"])
            actions[a] += 1
            entry = {"i": calls, "t": t, "action": a, "executed": bool(executed),
                     "note": reply["note"], "p_exec": round(p_exec, 2), "outcome": ""}
            if executed == "EINSTIEG":
                open_idx = calls
            elif executed == "AUSSTIEG":
                rp = extra["realized_pct"]
                entry["realized_pct"] = rp
                entry["outcome"] = f"{de(rp, 1)} % netto realisiert"
                link_exit_to_entry(diary, open_idx, t, rp)
                open_idx = None
            elif blocked:
                blocked_n += 1
                entry["outcome"] = "AUSSTIEG blockiert (Verlust-Verbot) — Position bleibt"
            elif executed is None:
                noop_n += 1
                entry["outcome"] = "nicht ausführbar (Verb passt nicht zur Position)"
            diary.append(entry)
            if reply["profit_floor_pct"] is not None:
                floors.append(reply["profit_floor_pct"])
            next_checks.append(reply["next_check_hours"])
            call_log.update({"action": a, "executed": executed, "blocked": blocked,
                             "next_check_hours": reply["next_check_hours"],
                             "profit_floor_pct": reply["profit_floor_pct"],
                             "note": reply["note"]})
            last_p = p_ref
            t = t + reply["next_check_hours"] * H_MS
        with open(os.path.join(calls_dir, f"c{calls:04d}_{t_dec}.json"),
                  "w", encoding="utf-8") as f:
            json.dump(call_log, f, ensure_ascii=False, indent=1)
        if verbose and calls % 10 == 0:
            print(f"      [{bot} s{seed}] call {calls} ({invalid} invalid) …", flush=True)

    # Stichtag-Bewertung (V6-7: offene Positionen zum Schlusskurs)
    val = acc.value_usdt(p_end)
    bound = acc.btc * p_end
    underwater = bool(acc.btc > 0 and not acc.never_loss_ok(p_end))
    # Zeit im Markt
    in_mkt_ms = 0
    entry_t = None
    for e in diary:
        if e["action"] == "EINSTIEG" and e["executed"]:
            entry_t = e["t"]
        elif e["action"] == "AUSSTIEG" and e["executed"] and entry_t is not None:
            in_mkt_ms += min(e["t"], t_hi) - entry_t
            entry_t = None
    if entry_t is not None:
        in_mkt_ms += t_hi - entry_t
    pcts = [e["realized_pct"] for e in diary if e.get("realized_pct") is not None]
    n3 = max(1, len(pcts) // 3) if pcts else 0
    run = {
        "bot": bot, "seed": seed, "arm": arm, "fee_side": fee_side,
        "window": [fmt_utc(t0), fmt_utc(t_hi)],
        "calls": calls, "budget": budget, "invalid": invalid,
        "frozen": frozen or "nein",
        "endkapital_usdt": round(val, 2),
        "rendite_pct": round((val / START_USDT - 1) * 100, 2),
        "realisiert_usdt": round(acc.usdt, 2),
        "gebunden_usdt": round(bound, 2),
        "gebunden_unter_wasser": underwater,
        "zeit_im_markt_pct": round(in_mkt_ms / max(t_hi - t0, 1) * 100, 2),
        "einstiege": actions["EINSTIEG"], "ausstiege": actions["AUSSTIEG"],
        "trades": acc.n_trades,
        "zyklen_gewinn_pct": pcts,
        "avg_zyklus_pct": round(sum(pcts) / len(pcts), 2) if pcts else None,
        "best_zyklus_pct": round(max(pcts), 2) if pcts else None,
        "lernkurve_erstes_drittel_pct": round(sum(pcts[:n3]) / n3, 2) if pcts else None,
        "lernkurve_letztes_drittel_pct": round(sum(pcts[-n3:]) / n3, 2) if pcts else None,
        "gebuehren_usdt": round(acc.fees_paid_usdt, 4),
        "invalid_rate": round(invalid / calls, 4) if calls else 0.0,
        "selbst_wiedersehen": {
            "avg_next_check_h": round(sum(next_checks) / len(next_checks), 1) if next_checks else None,
            "min_next_check_h": min(next_checks) if next_checks else None,
            "max_next_check_h": max(next_checks) if next_checks else None},
        "actions": actions, "exit_blockiert": blocked_n, "noop": noop_n,
        "profit_floors_declared": floors,
        "diary": diary,
    }
    with open(os.path.join(out_dir, "run.json"), "w", encoding="utf-8") as f:
        json.dump(run, f, ensure_ascii=False, indent=1)
    return run


# ---------------------------------------------------------------- Baselines + Report (§4)
def run_zufall_band(mk: Market, fee_side: float, t_hi: int, seed: int, n: int = 9) -> list[float]:
    """Null-Band: n Zufalls-Walker mit Wochen-Takt (wie R-Zufall, ohne Verlust-Verbot —
    Referenz „was Glück tut"), je Seed-Runde neu gewürfelt. Gebühren-Tod sichtbar."""
    rng = np.random.default_rng(seed * 1000 + 42)
    T1d, C1d, dt1d = mk.T1d, mk.C1d, pdm.DT_MS["1d"]
    p_end = float(mk.c1[min(int(np.searchsorted(mk.exec_t, t_hi, side="right")),
                            len(mk.c1) - 1)])
    outs = []
    for w in range(n):
        acc = Account(f"Z{w + 1}", fee_side)
        week = -1
        for i in range(len(T1d)):
            t_dec = int(T1d[i]) + dt1d
            if t_dec < mk.t0 or t_dec > t_hi:
                continue
            wk = int(T1d[i] // (7 * 24 * 3_600_000))
            p_exec = mk.exec_price(t_dec)
            if wk == week:
                continue
            week = wk
            if acc.btc > 0:
                acc.sell(p_exec, t_dec, "ZUFALL")
            elif rng.random() < 0.5:
                acc.buy("FULL", p_exec, t_dec, "ZUFALL", None)
        outs.append(round(acc.value_usdt(p_end), 2))
    return outs


def build_report(arm: str, mk: Market, base_dir: str, fee_side: float, t_hi: int,
                 seeds=SEED_ROUNDS, smoke: bool = False) -> dict:
    """§4-Audit: kein Turnier — Kennzahlen + Maßstab (B&H/DCA/Zufalls-Band/Seed-Streuung)."""
    import glob
    runs = []
    for path in sorted(glob.glob(os.path.join(base_dir, "s*", "*", "run.json"))):
        with open(path, encoding="utf-8") as f:
            runs.append(json.load(f))
    p_end = float(mk.c1[min(int(np.searchsorted(mk.exec_t, t_hi, side="right")),
                            len(mk.c1) - 1)])
    bnh = run_referenz(mk, "R-B&H", fee_side, t_hi)
    dca = run_referenz(mk, "R-DCA", fee_side, t_hi)
    random_band = {f"s{s}": run_zufall_band(mk, fee_side, t_hi, s) for s in seeds}
    report = {
        "manifest": {
            "version": f"robo-v6-frei-{arm}" + ("-smoke" if smoke else ""),
            "registry": "WP-033 v2 (G1'-GO 2026-11-27; D-V6-2/4/6/7 je Empfehlung)",
            "arm": arm, "smoke": smoke,
            "lm": {"base": LM_BASE, "model": MODEL, "temperature": "Modell-Default (nicht gesetzt)",
                   "thinking": "disabled (F-9)", "max_tokens": MAX_TOKENS,
                   "max_retries": MAX_RETRIES, "seed": "je Instanz eindeutig (Runde×100+Bot-Index)"},
            "bots": list(BOTS), "seed_rounds": list(seeds), "budget_calls": BUDGET_CALLS,
            "next_check_klemme_h": [NEXT_CHECK_MIN_H, NEXT_CHECK_MAX_H],
            "window": [fmt_utc(mk.t0), fmt_utc(t_hi)],
            "stichtag": fmt_utc(t_hi), "p_end": round(p_end, 2),
            "regeln": "Verlust-Verbot erzwungen · Re-Entry sofort (D-V6-7) · kein stiller Fallback · "
                      "INVALID zählt gegen Budget · Ausführung nächste 1m-Close (D-4) · 0,4 % RT",
            "i7": "Labor-Experiment — kein OOS-Claim, kein Handelssignal-Beleg (E1–E4 2027, D-45a)"},
        "instances": runs,
        "baselines": {"b_and_h_usdt": round(bnh.value_usdt(p_end), 2),
                      "dca_usdt": round(dca.value_usdt(p_end), 2),
                      "zufall_band": random_band},
    }
    os.makedirs(base_dir, exist_ok=True)
    with open(os.path.join(base_dir, f"report_{arm}.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)

    # Summary (lesbar, Audit-Stil)
    by_bot: dict[str, list[dict]] = {}
    for r in runs:
        by_bot.setdefault(r["bot"], []).append(r)
    lines = [f"# v6-FREI Audit — {arm.upper()}{' (+ SMOKE)' if smoke else ''} (WP-033 §4, kein Turnier)", "",
             f"**LM:** {LM_BASE} · {MODEL} · Modell-Default-Temp · thinking off (F-9) · "
             f"**Budget:** {BUDGET_CALLS} Calls/Instanz · **Fenster:** {fmt_utc(mk.t0)} → {fmt_utc(t_hi)} · "
             f"**Stichtag-Kurs:** {p_end:,.0f} USDT", "",
             f"**Maßstab:** B&H {bnh.value_usdt(p_end):,.0f} $ · DCA {dca.value_usdt(p_end):,.0f} $ · "
             f"Zufalls-Band {min(min(v) for v in random_band.values()):,.0f}–"
             f"{max(max(v) for v in random_band.values()):,.0f} $ (Gebühren-Tod)", "",
             "| Bot | Seeds | Endkapital je Seed ($) | Ø | realisiert | gebunden (unter Wasser?) | Zeit im Markt | "
             "Einstiege | Ø Zyklus | Lernkurve (1./3. → 3./3.) | Calls | INVALID | ø next_check |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for bot in sorted(by_bot):
        rs = sorted(by_bot[bot], key=lambda r: r["seed"])
        vals = ", ".join(f"{r['endkapital_usdt']:,.0f}" for r in rs)
        avg = sum(r["endkapital_usdt"] for r in rs) / len(rs)
        real = ", ".join(f"{r['realisiert_usdt']:,.0f}" for r in rs)
        geb = ", ".join(f"{r['gebunden_usdt']:,.0f}{' ⚠' if r['gebunden_unter_wasser'] else ''}" for r in rs)
        zit = ", ".join(f"{r['zeit_im_markt_pct']:.0f} %" for r in rs)
        ein = sum(r["einstiege"] for r in rs)
        avgs = [r["avg_zyklus_pct"] for r in rs if r["avg_zyklus_pct"] is not None]
        avg_z = de(sum(avgs) / len(avgs), 1) + " %" if avgs else "—"
        ler = ", ".join(f"{r['lernkurve_erstes_drittel_pct']}→{r['lernkurve_letztes_drittel_pct']}"
                        for r in rs)
        calls = ", ".join(str(r["calls"]) for r in rs)
        inv = ", ".join(str(r["invalid"]) for r in rs)
        nch = [r["selbst_wiedersehen"]["avg_next_check_h"] for r in rs if r["selbst_wiedersehen"]["avg_next_check_h"]]
        nch_s = de(sum(nch) / len(nch), 0) + " h" if nch else "—"
        lines.append(f"| {bot} | {len(rs)} | {vals} | {avg:,.0f} | {real} | {geb} | {zit} | "
                     f"{ein} | {avg_z} | {ler} | {calls} | {inv} | {nch_s} |")
    lines += ["", "> Interpretations-Schutz: Best-of-9 gewinnt per Zufall — ein „Bester“ zählt nur "
              "gegen Baseline/Null (WP-033 §4). Labor-Ebene (I-7), kein OOS-Claim (D-21/D-45a)."]
    with open(os.path.join(base_dir, f"summary_{arm}.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[robo_v6/{arm}] Report → {os.path.join(base_dir, f'summary_{arm}.md')}", flush=True)
    return report


# ---------------------------------------------------------------- Hauptlauf
def run(arms, seeds, bots, fee_side, t_hi=None, smoke=False, limit_days=0,
        limit_calls=0) -> dict:
    t_start = time.time()
    print(f"[robo_v6] LM Studio @ {LM_URL} · Modell {MODEL} · Budget {BUDGET_CALLS} Calls/Instanz · "
          f"{'SMOKE' if smoke else 'GEZÄHLT'}", flush=True)
    mk = Market()
    sig = build_signal(mk)
    if t_hi is None:
        t_hi = mk.t1_end
    if limit_days:
        t_hi = min(t_hi, int(mk.t0 + limit_days * DAY_MS))
    lv = LongView(mk)
    print(f"[robo_v6] Fenster: {fmt_utc(mk.t0)} → {fmt_utc(t_hi)} · Bots {len(bots)} × "
          f"Seeds {list(seeds)} × Arme {list(arms)} · Instanzen: {len(bots) * len(seeds) * len(arms)}",
          flush=True)
    results = {}
    for arm in arms:
        for sb in seeds:
            for bot in bots:
                seed = sb * 100 + int(bot[1:])            # V6-8: eindeutig je Instanz
                if smoke:
                    out_dir = os.path.join(OUT_BASE, f"v6_frei_{arm}_smoke", f"s{sb}", bot)
                else:
                    out_dir = os.path.join(OUT_BASE, "v6_frei", arm, f"s{sb}", bot)
                print(f"   [{arm}/s{sb}/{bot}] seed={seed} …", flush=True)
                r = run_instance(mk, sig, lv, bot, seed, arm, fee_side, t_hi, out_dir,
                                 limit_calls=limit_calls)
                results[f"{arm}/s{sb}/{bot}"] = r
                print(f"   [{arm}/s{sb}/{bot}] Ende: {r['endkapital_usdt']:,.2f} $ · "
                      f"calls={r['calls']} · invalid={r['invalid']} · "
                      f"einstiege={r['einstiege']} · freeze={r['frozen']}", flush=True)
        base = (os.path.join(OUT_BASE, f"v6_frei_{arm}_smoke") if smoke
                else os.path.join(OUT_BASE, "v6_frei", arm))
        build_report(arm, mk, base, fee_side, t_hi, seeds=seeds, smoke=smoke)
    print(f"[robo_v6] fertig in {time.time() - t_start:.0f}s", flush=True)
    return results


# ---------------------------------------------------------------- Selbsttests (G2)
def selftest(with_market: bool = False) -> bool:
    print("=== robo_v6_frei SELFTEST ===", flush=True)
    ok = True

    def st(name, cond, extra=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  [{'OK' if cond else 'FAIL'}] {name} {extra}", flush=True)

    # t1 Parse: Verben + Synonyme + Fences
    r = parse_bot_reply('```json\n{"action": "einstieg", "note": "Verdichtung, Restweg reicht", '
                        '"next_check_hours": 24, "profit_floor_pct": 1.5}\n```')
    st("t1a_parse_verb+fences", r["action"] == "EINSTIEG" and r["next_check_hours"] == 24
       and r["profit_floor_pct"] == 1.5)
    r2 = parse_bot_reply('{"action": "Verkauf", "note": "", "next_check_hours": 3}')
    st("t1b_synonym_verkauf", r2["action"] == "AUSSTIEG" and r2["profit_floor_pct"] is None)
    for bad in ('{"action": "SPIEL", "next_check_hours": 5}',
                '{"action": "WARTEN"}', "gar kein json"):
        try:
            parse_bot_reply(bad)
            st("t1c_struktur_fehler", False, f"({bad!r} wurde akzeptiert)")
        except ValueError:
            pass
    st("t1c_struktur_fehler", True)

    # t2 next_check-Klemme (Infrastruktur, 1…720)
    st("t2a_klemme_unten", parse_bot_reply('{"action": "WARTEN", "next_check_hours": 0}')
       ["next_check_hours"] == 1)
    st("t2b_klemme_oben", parse_bot_reply('{"action": "PARKEN", "next_check_hours": 100000}')
       ["next_check_hours"] == 720)

    # t3 INVALID: Studio weg → reply=None nach MAX_RETRIES, nie stiller Fallback
    class Boom:
        def __init__(self, *a, **k): pass
        def __enter__(self): raise OSError("studio weg")
        def __exit__(self, *a): return False
    saved_urlopen = urllib.request.urlopen
    try:
        urllib.request.urlopen = Boom
        reply, raw, err, attempts = llm_decide(SYSTEM, "x", 101)
        st("t3a_invalid_nach_retries", reply is None and attempts == MAX_RETRIES)
    finally:
        urllib.request.urlopen = saved_urlopen

    # t4 Verlust-Verbot: AUSSTIEG unter Break-even blockiert, Position bleibt
    acc = Account("T4", 0.002)
    acc.buy("FULL", 100.0, 0, "t", None, forced_full=True)     # Break-even-Kurs ≈ 100,40 (inkl. Gebühr)
    stt = {"pos": "im Markt", "entry": 100.0, "entry_t": 0, "blocked_exit": False}
    executed, blocked, _ = apply_action(acc, stt, "AUSSTIEG", 100.0, 1, "test")
    st("t4a_exit_blockiert", executed is None and blocked == "verlust-verbot"
       and stt["blocked_exit"] and acc.btc > 0)
    # exakt Break-even (inkl. Gebühr) ist erlaubt
    p_be = acc.cost_basis / (acc.btc * (1 - acc.fee))
    executed, blocked, extra = apply_action(acc, stt, "AUSSTIEG", p_be, 2, "test")
    st("t4b_exit_breakeven_ok", executed == "AUSSTIEG" and extra["realized_pct"] >= 0.0)

    # t5 Re-Entry sofort (D-V6-7): nach Verkauf Einstieg ÜBER dem Ausstieg erlaubt
    acc2 = Account("T5", 0.002)
    acc2.buy("FULL", 100.0, 0, "t", None, forced_full=True)
    st5 = {"pos": "im Markt", "entry": 100.0, "entry_t": 0, "blocked_exit": False}
    apply_action(acc2, st5, "AUSSTIEG", 200.0, 1, "t")     # Gewinn-Verkauf, cap wäre 199,2
    executed, blocked, _ = apply_action(acc2, st5, "EINSTIEG", 300.0, 2, "t")
    st("t5_reentry_sofort_ohne_deckel", executed == "EINSTIEG" and st5["entry"] == 300.0,
       "(300 > 200×0,996² — v5c-Deckel gestrichen)")

    # t6 Maskierung: natural mit Datum/Preis, masked OHNE
    class FakeAcc:
        fee = 0.002
        usdt = 1000.0
        btc = 0.0
        cost_basis = 0.0
        n_trades = 0
        fees_paid_usdt = 0.0
        def value_usdt(self, p): return 1000.0
    ms = {"bein": "aufwärts", "amp_pct": 2.113, "dur_days": 9.5}
    lt = {"p_ref": 62345.0, "ath_pct": -12.4, "dd365_pct": -12.4, "d30_pct": -8.1,
          "d7_pct": 3.4, "pos30_pct": 23.0}
    stt6 = {"pos": "geparkt", "entry": None, "entry_t": None, "blocked_exit": False}
    pn = build_user_prompt("natural", "F3", 1618361600000, 62345.0, ms, lt, FakeAcc(), stt6, [])
    pm = build_user_prompt("masked", "F3", 1618361600000, 62345.0, ms, lt, FakeAcc(), stt6, [])
    st("t6a_natural_mit_datum_und_preis", "2021-04-14" in pn and "62.345" in pn)
    st("t6b_masked_sauber", masked_prompt_is_clean(pm), "(kein Datum, keine 4+stelligen Zahlen)")
    st("t6c_masked_ohne_kurs", "62.345" not in pm and "62,345" not in pm)

    # t7 Tagebuch-Annotation: WARTEN → Ausgang; EINSTIEG → AUSSTIEG verlinkt
    acc7 = Account("T7", 0.002)
    acc7.buy("FULL", 100.0, 0, "t", None, forced_full=True)    # frisches Konto im Markt
    diary = [{"i": 1, "t": 0, "action": "EINSTIEG", "executed": True, "note": "n1",
              "p_exec": 100.0, "outcome": ""}]
    annotate_last_entry(diary, 1, 10 * DAY_MS, 110.0, 100.0, acc7)
    st("t7a_offen_annotiert", "offen" in diary[0]["outcome"])
    diary2 = [{"i": 1, "t": 0, "action": "WARTEN", "executed": True, "note": "n2",
               "p_exec": 100.0, "outcome": ""}]
    annotate_last_entry(diary2, None, 10 * DAY_MS, 95.0, 100.0, acc)
    st("t7b_wait_danach", "95,0" in diary2[0]["outcome"].replace("-", "−")
       or "−5,0" in diary2[0]["outcome"] or "5,0" in diary2[0]["outcome"],
       f"({diary2[0]['outcome']})")
    diary3 = [{"i": 1, "t": 0, "action": "EINSTIEG", "executed": True, "note": "n3",
               "p_exec": 100.0, "outcome": "offen: +5,0 % netto seit Einstieg"},
              {"i": 2, "t": 12 * DAY_MS, "action": "AUSSTIEG", "executed": True, "note": "n4",
               "p_exec": 108.0, "outcome": "8,0 % netto realisiert", "realized_pct": 8.0}]
    link_exit_to_entry(diary3, 1, 12 * DAY_MS, 8.0)
    st("t7c_exit_verlinkt", "AUSSTIEG" in diary3[0]["outcome"] and "in 12 Tagen" in diary3[0]["outcome"])

    # t8 Budget/Freeze: Stub-LLM, limit_calls greift; INVALID-Ersatzweck +24 h
    calls_seen = []
    def stub_llm(system, user, seed):
        calls_seen.append(user)
        return {"action": "WARTEN", "note": "s", "next_check_hours": 1,
                "profit_floor_pct": None}, "raw", None, 1
    mk_ok = with_market
    if mk_ok:
        mk = Market()
        sig = build_signal(mk)
        lv = LongView(mk)
        out = os.path.join("/tmp", "opencode", "v6_selftest")
        r = run_instance(mk, sig, lv, "F1", 101, "natural", 0.002,
                         int(mk.t0 + 30 * DAY_MS), out, limit_calls=3, llm_fn=stub_llm)
        st("t8a_limit_calls", r["calls"] == 3 and r["frozen"] == "limit" and r["trades"] == 0)
        st("t8b_diary_gespeichert", len(r["diary"]) == 3 and r["diary"][0]["action"] == "WARTEN")
    else:
        st("t8_budget_freeze", True, "(übersprungen — nur mit --market)")

    # t9 Langfrist-Sicht kausal (nur mit --market; ath_dist ≤ 0 per Konstruktion)
    if mk_ok:
        rng = np.random.default_rng(7)
        ts = mk.t0 + rng.random(60) * (mk.t1_end - mk.t0)
        bad_ath = bad_pos = 0
        for t in ts:
            lt = lv.at(int(t))
            if lt["ath_pct"] > 1e-9:
                bad_ath += 1
            # frische Ausbrüche dürfen < 0 / > 100 sein (informativ) — nur grobe Unsinne abweisen
            if not (-50 <= lt["pos30_pct"] <= 150):
                bad_pos += 1
        st("t9a_ath_kausal_le0", bad_ath == 0, f"(Verstöße: {bad_ath}/60)")
        st("t9b_pos30_plausibel", bad_pos == 0, f"(Verstöße: {bad_pos}/60)")
        lt0 = lv.at(mk.t0 + 400 * DAY_MS)
        st("t9c_felder_befuellt", all(np.isfinite(lt0[k]) for k in
                                      ("ath_pct", "dd365_pct", "d30_pct", "d7_pct", "pos30_pct")))
    else:
        st("t9_langfrist_kausal", True, "(übersprungen — nur mit --market)")

    # t10 LM Studio erreichbar + Modell gelistet (127.0.0.1:1234 — localhost geht nicht aus WSL)
    try:
        with urllib.request.urlopen(LM_BASE + "/v1/models", timeout=8) as r:
            models = json.loads(r.read())["data"]
        st("t10_lm_studio", any(m["id"] == MODEL for m in models), f"({LM_BASE})")
    except Exception as ex:
        st("t10_lm_studio", False, f"({LM_BASE} nicht erreichbar: {ex})")

    print(f"=== SELFTEST {'GRÜN' if ok else 'ROT'} ===", flush=True)
    return ok


def probe() -> bool:
    """LM Studio + Mini-Entscheidung über die volle Kette (Prompt → Parse)."""
    try:
        with urllib.request.urlopen(LM_BASE + "/v1/models", timeout=8) as r:
            models = json.loads(r.read())["data"]
        print(f"[probe] Modelle: {[m['id'] for m in models]}", flush=True)
        assert any(m["id"] == MODEL for m in models), f"{MODEL} nicht geladen"
        user = ("DU BIST: F0 (Probe)\n"
                "Moment: 2030-01-01 00:00 UTC · letzter Kurs: 100.000 USDT\n"
                "Modell-Lesart (12h): Bein aufwärts · Restweg 2,000 % · Restdauer 10 Tage\n"
                "Antworte mit einem gültigen JSON gemäß System.")
        reply, raw, err, att = llm_decide(SYSTEM, user, 999)
        if reply is None:
            print(f"[probe] FAIL: {err} (attempts={att})", flush=True)
            return False
        print(f"[probe] OK: {reply} (attempts={att})", flush=True)
        return True
    except Exception as ex:
        print(f"[probe] FAIL: {ex}", flush=True)
        return False


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--market", action="store_true",
                    help="Selbsttests mit Markt-Last (Langfrist-Sicht kausal, Budget-Freeze)")
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--arm", choices=("natural", "masked", "both"), default="natural")
    ap.add_argument("--seeds", default="1,2,3", help="Seed-Runden (D-V6-6: ≥ 3)")
    ap.add_argument("--bots", default=",".join(BOTS))
    ap.add_argument("--fee-side", type=float, default=FEE_SIDE_V3)
    ap.add_argument("--limit-days", type=int, default=0)
    ap.add_argument("--limit-calls", type=int, default=0, help="pro Instanz (Smoke/Test)")
    ap.add_argument("--smoke", action="store_true",
                    help="schreibt in *_smoke/ statt kanonische Verzeichnisse (F-8-Lektion)")
    ap.add_argument("--report-only", action="store_true",
                    help="Report aus vorhandenen run.json rebuilding (kein LLM)")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest(with_market=a.market) else 1)
    if a.probe:
        sys.exit(0 if probe() else 1)
    arms = ("natural", "masked") if a.arm == "both" else (a.arm,)
    seeds = tuple(int(x) for x in a.seeds.split(",") if x.strip())
    bots = tuple(b.strip() for b in a.bots.split(",") if b.strip())
    if a.report_only:
        mk = Market()
        t_hi = mk.t1_end if not a.limit_days else int(mk.t0 + a.limit_days * DAY_MS)
        for arm in arms:
            base = (os.path.join(OUT_BASE, f"v6_frei_{arm}_smoke") if a.smoke
                    else os.path.join(OUT_BASE, "v6_frei", arm))
            build_report(arm, mk, base, a.fee_side, t_hi, seeds=seeds, smoke=a.smoke)
        sys.exit(0)
    run(arms, seeds, bots, a.fee_side, None, a.smoke, a.limit_days, a.limit_calls)
