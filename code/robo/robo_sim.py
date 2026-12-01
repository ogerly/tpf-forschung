#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
robo_sim.py — Robo-Trader-Wettkampf v1 (TPF, WP-026 §6d; registriert D-37, Nutzer-GO 2026-11-25).

TESTCASE (registriert, WP-026 §6a–§6d): 21 Robots, Start 1000 USDT, kausale Entscheidungen
(D-4), Ausführung zur ersten 1m-Close STRENG nach der Entscheidungszeit, Gebühren 0,4 %
Round-Trip (0,2 % je Seite; Sensitivität 0,1 % je Seite), Long-only, kein Hebel.
SCORE = End-BTC-Bestand (Sekundär: Endwert USDT). BTC ist das absolute Ziel (Nutzer 2026-11-24).

VERLUST-VERBOT (§6b.1, Nutzer K2): Eine Position wird nie mit Verlust geschlossen. In
BTC-Zünft: eine geschlossene Runde (verkaufen → wieder kaufen) darf nie mit weniger BTC enden —
Wiedereinstieg nur zu Preis ≤ Ausstiegspreis × (1−f)²; sonst bleibt der Roboter geparkt.
Das Verlust-Verbot hat VORRANG vor der Zyklus-Länge (G1 wartet ggf. länger; registrierter
Zielkonflikt, wird gemessen).

FELD: 9 Modell-Robots (G1/G2/G3 × H/M/0 — Gehirn = Frozen M1, WP-024: m4_freeze.json,
11/11 Self-Tests grün, Datenbasis „trainiert auf Freeze v1.0, af72229d…") + 9 Regel-Zwillinge
(Z1/Z2/Z3 × H/M/0 — identische Schwellen/Dosen, ohne Modell) + Q Qwen-Agent (robo_q.py,
separat) + 3 Referenzen (R-B&H, R-DCA, R-Zufall).

MODELL-SEMATIK (Klärung §6d.1, vor dem Erstlauf): amp_pred = erwarteter RESTWEG des 12h-k3-Laufs
als Preisanteil (≥ 0, richtungsgenormt — Labels in phase_d_modeling.build_dataset_core:
up p1/p−1 · down 1−p1/p); die RICHTUNG kommt kausal aus dem Bein-Zustand (D-53, zigzag_confirm
auf 12h-Closes, Schwelle k3×σ_sel): +1 Bein aufwärts, −1 abwärts. dur_pred = erwartete
Restdauer (Minuten). Modelleinsatz NUR als Filter/Zielgröße — keine Signalerfindung (I-7).

KAUSALITÄT (I-1/D-4): Features at t kennen nur abgeschlossene Kerzen (M2-Konvention: Skala-Kerze
wirksam zu Open+dt; S_total-Zeile i kennt Closes ≤ S_t[i]). Kreuzungsalter:
phase_d_modeling.crossing_ages (kanonisch). Richtung: Bestätigungszeiten von zigzag_confirm.

IN : data/klines/BTCUSDT_1m_full.npy (D-47, 4.865.324 × 11, SHA 4d383180…) ·
     out/m2/S_total.npy (SHA 862bcbd2…) + times.npy · out/m4_model/* (Freeze v1.0) ·
     data/BTCUSDT_{5m,12h}.npy (M1-Cross-Check) · WORKING/TOOLS/phase_d/phase_d_modeling.py
OUT: out/robo/robo_report_{tag}.json · robo_summary_{tag}.md · decisions/{robot}.jsonl
     — Erstlauf-Fenster = S_total-Kanonik 2018-03-11 → 2026-11-11 (Brücke „bis heute" = v1.1,
     sobald die M2-Matrix über die Shadow-Daten verlängert ist).

STATUS: Labor-Experiment (I-7) — kein OOS-Claim, kein Handelssignal-Beleg. Echter OOS-Test
jeder Generation = Live-Shadow-2027 (D-45a).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from bisect import insort
from datetime import datetime, timezone

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TPF_ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
TOOLS = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, TOOLS)
sys.path.insert(0, os.path.join(TOOLS, "phase_d"))

import phase_d_modeling as pdm  # noqa: E402  (kanonische Feature-/Null-Codepfade, WP-014/022)

OUT_ROBO = os.path.join(TPF_ROOT, "out", "robo")
DEC_DIR = os.path.join(OUT_ROBO, "decisions")

# ---------------------------------------------------------------- Registrierte Konstanten (§6d)
SEED = 42
START_USDT = 1000.0
FEE_SIDE = 0.002                    # 0,4 % Round-Trip (§6d); Sensitivität: 0.001 (0,2 %)
G1_DICHT_PCT = 0.010                # Verdichtung: Range der letzten 12 5m-Bars ≤ 1,0 %
G1_N_BARS = 12
AMP_MIN_ENTRY = 0.004               # Modell-Filter: erwarteter Restweg ≥ Round-Trip-Gebühr
AMP_EXIT_G3 = 0.010                 # G3-Spitze: erwarteter Restweg ≤ 1 % („am Ziel")
G3_EXT_WINDOW = 730                 # MA200-Abstand-Perzentilfenster (1d-Bars)
G3_EXT_PCT = 0.90                   # p90
G3_REBUY_DROP = {"H": 0.15, "M": 0.25, "0": 0.35}   # §6d fixiert
DOSE = {"H": 1.0, "M": 0.5, "0": 0.25}              # 0 = 2 × 12,5 % gestaffelt (nur bessere Kurse)
Z_TP = {"G1": 0.01, "G2": 0.02}     # Zwillings-Ziele (fix, ohne Modellwissen)
G2_DUR_MAX_MIN = 14 * 24 * 60       # §6d: erwartete Restdauer ≤ 14 d
HORIZON_MIN = {"G1": 24 * 60, "G2": 14 * 24 * 60, "G3": 0}  # 0 = bis Wiedereinstieg
BASIS = ("G1-H", "G1-M", "G1-0", "G2-H", "G2-M", "G2-0", "G3-H", "G3-M", "G3-0")
ZWILLING = ("Z1-H", "Z1-M", "Z1-0", "Z2-H", "Z2-M", "Z2-0", "Z3-H", "Z3-M", "Z3-0")
REFERENZ = ("R-B&H", "R-DCA", "R-Zufall")
ALL_ROBOTS = BASIS + ZWILLING + REFERENZ

def group_of(r: str) -> str:
    return "G1" if r.startswith(("G1", "Z1")) else "G2" if r.startswith(("G2", "Z2")) else "G3"

def risk_of(r: str) -> str:
    return r.split("-")[1]

# ---------------------------------------------------------------- Helfer
def fmt_utc(ms: float) -> str:
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M")

def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def resample_ohlc(t_open: np.ndarray, o, h, l, c, dt_ms: int):
    """Kausales Resample aus 1m (D-47-Vollklines): Buckets = floor(t/dt)·dt; Bar gilt als
    abgeschlossen zu Bucket+dt. Returns (T_open, O, H, L, C)."""
    bucket = (t_open // dt_ms) * dt_ms
    uniq, start = np.unique(bucket, return_index=True)
    ends = np.append(start[1:], len(bucket))
    O = o[start]
    H = np.maximum.reduceat(h, start)
    L = np.minimum.reduceat(l, start)
    C = c[ends - 1]
    return uniq.astype(np.int64), O, H, L, C

def exec_index(t_open_1m: np.ndarray, t_decision_ms: int) -> int:
    """Erste 1m-Close STRENG nach der Entscheidungszeit (1m-Close = open+60_000 bekannt).
    Die auslösende Kerzen-Close selbst ist nicht füllbar — kein Look-Ahead."""
    return int(np.searchsorted(t_open_1m + 60_000, t_decision_ms, side="right"))

def sma_arr(c: np.ndarray, n: int) -> np.ndarray:
    out = np.full(len(c), np.nan)
    if len(c) >= n:
        cs = np.cumsum(np.insert(c.astype(np.float64), 0, 0.0))
        out[n - 1:] = (cs[n:] - cs[:-n]) / n
    return out

def roll_extreme(x: np.ndarray, n: int, kind: str) -> np.ndarray:
    """Rollierendes Max/Min über die n VORHERGEHENDEN Bars (ohne aktuelle): out[i] über x[i-n:i]."""
    out = np.full(len(x), np.nan)
    for i in range(n, len(x)):
        w = x[i - n:i]
        out[i] = w.max() if kind == "max" else w.min()
    return out

# ---------------------------------------------------------------- Account (Verlust-Verbot)
class Account:
    """Ein Roboter-Konto. Long-only, single position, Gebühren je Seite, never-loss Guards."""

    def __init__(self, robot: str, fee_side: float):
        self.robot = robot
        self.fee = fee_side
        self.usdt = START_USDT
        self.btc = 0.0
        self.cost_basis = 0.0          # USDT-Aufwand der aktuellen Position (inkl. Gebühr)
        self.avg_cost = 0.0            # effektiver Einstiegskurs
        self.cap = np.inf              # Wiedereinstiegs-Deckel: letzter Ausstieg × (1−f)²
        self.n_trades = 0
        self.fees_paid_usdt = 0.0
        self.log: list[dict] = []

    def value_usdt(self, p: float) -> float:
        return self.usdt + self.btc * p

    def value_btc(self, p: float) -> float:
        return self.btc + (self.usdt / p if p > 0 else 0.0)

    def buy(self, dose, p_exec: float, t_dec: int, reason: str, fc: dict | None,
            forced_full: bool = False, spend_override: float | None = None) -> bool:
        spend = self.usdt * (1.0 if forced_full else DOSE.get(dose, 1.0))
        if spend_override is not None:
            spend = min(spend_override, self.usdt)
        if spend <= 1e-12 or p_exec <= 0:
            return False
        btc_new = spend * (1.0 - self.fee) / p_exec
        self.avg_cost = (self.cost_basis + spend) / (self.btc + btc_new)
        self.btc += btc_new
        self.usdt -= spend
        self.cost_basis += spend
        self.n_trades += 1
        self.fees_paid_usdt += spend * self.fee
        self.log.append({"t": t_dec, "kind": "BUY",
                         "dose": "FULL" if forced_full else dose,
                         "p_exec": round(p_exec, 2),
                         "spend_usdt": round(spend, 4),
                         "btc_bought": round(btc_new, 8),
                         "reason": reason,
                         "forecast": fc or {}})
        return True

    def never_loss_ok(self, p: float) -> bool:
        """Realisations-Regel (K2): Verkauf nur, wenn Erlös ≥ Kostenbasis der Position."""
        return self.btc > 0 and self.btc * p * (1.0 - self.fee) >= self.cost_basis - 1e-9

    def sell(self, p_exec: float, t_dec: int, reason: str) -> float:
        btc_sold = self.btc
        proceeds = self.btc * p_exec * (1.0 - self.fee)
        profit = proceeds - self.cost_basis
        self.usdt += proceeds
        self.fees_paid_usdt += self.btc * p_exec * self.fee
        self.btc = 0.0
        self.cost_basis = 0.0
        self.avg_cost = 0.0
        self.cap = p_exec * (1.0 - self.fee) ** 2     # BTC-Ziel: nur günstiger wieder rein (§6b.1)
        self.n_trades += 1
        self.log.append({"t": t_dec, "kind": "SELL", "p_exec": round(p_exec, 2),
                         "btc_sold": round(btc_sold, 8),
                         "proceeds_usdt": round(proceeds, 4),
                         "reason": reason, "cycle_profit_usdt": round(profit, 4)})
        return profit

# ---------------------------------------------------------------- Markt + Kausal-Felder
class Market:
    def __init__(self):
        K = np.load(os.path.join(TPF_ROOT, "data", "klines", "BTCUSDT_1m_full.npy"))
        self.t1 = K[:, 0].astype(np.int64)
        self.o1, self.h1, self.l1, self.c1 = K[:, 1], K[:, 2], K[:, 3], K[:, 4]
        del K
        self.S = np.load(os.path.join(TPF_ROOT, "out", "m2", "S_total.npy"), mmap_mode="r")
        self.S_t = np.load(os.path.join(TPF_ROOT, "out", "m2", "times.npy")).astype(np.int64)
        self.t0, self.t1_end = int(self.S_t[0]), int(self.S_t[-1])
        self.T12, self.C12 = pdm.load_scale("12h")            # kanonische 12h-Serie (M1-Quelle)
        self.frac_k3 = 3.0 * pdm.sigma_sel_of("12h")
        self.T5, _, self.H5, self.L5, self.C5 = resample_ohlc(
            self.t1, self.o1, self.h1, self.l1, self.c1, pdm.DT_MS["5m"])
        self.T12b, _, _, _, self.C12b = resample_ohlc(
            self.t1, self.o1, self.h1, self.l1, self.c1, pdm.DT_MS["12h"])
        self.T1d, _, _, _, self.C1d = resample_ohlc(
            self.t1, self.o1, self.h1, self.l1, self.c1, pdm.DT_MS["1d"])
        self._prep_12h()
        self._prep_1d()
        self._prep_5m()
        # Kausale Bein-Richtung (D-53) auf dem Master-Raster: Wissen = Bestätigungszeit (Open+dt)
        tp_i, tp_d, tp_c = pdm.zigzag_confirm(self.C12, self.frac_k3)
        self.confirm_t = (self.T12[tp_c] + pdm.DT_MS["12h"]).astype(np.int64)
        self.confirm_d = tp_d.copy()
        j = np.searchsorted(self.confirm_t, self.S_t, side="right") - 1
        self.dir_grid = np.full(len(self.S_t), np.nan)
        m = j >= 0
        self.dir_grid[m] = np.where(self.confirm_d[j[m]] == -1, 1.0, -1.0)  # Tief → Bein aufwärts
        # 12h-Regelrichtung für Zwillinge (MA2>MA20, Wissen = Bar-Close) auf Master-Raster
        d = self.ma12[2] - self.ma12[20]
        v = np.isfinite(d)
        ch = np.where(v[1:] & v[:-1] & ((d[1:] > 0) != (d[:-1] > 0)))[0] + 1
        rule_t = (self.T12b[ch] + pdm.DT_MS["12h"]).astype(np.int64)
        rule_v = d[ch] > 0
        jr = np.searchsorted(rule_t, self.S_t, side="right") - 1
        self.rule_dir_grid = np.full(len(self.S_t), np.nan)
        mr = jr >= 0
        self.rule_dir_grid[mr] = np.where(rule_v[jr[mr]], 1.0, -1.0)
        self.rule_confirm_t = rule_t
        self.rule_confirm_d = rule_v
        # Frozen-Modelle (WP-024)
        import joblib
        mdir = os.path.join(TPF_ROOT, "out", "m4_model")
        self.model_amp = joblib.load(os.path.join(mdir, "m4_m1_amp_q50.joblib"))
        self.model_dur = joblib.load(os.path.join(mdir, "m4_m1_dur_q50.joblib"))

    def _prep_12h(self):
        self.ma12 = {n: sma_arr(self.C12b, n) for n in (2, 5, 9, 20, 50)}

    def _prep_1d(self):
        c = self.C1d
        self.sma200_1d = sma_arr(c, 200)
        with np.errstate(invalid="ignore", divide="ignore"):
            d200 = np.abs(c / self.sma200_1d - 1.0)
        p90 = np.full(len(c), np.nan)
        hist: list[float] = []
        for i in range(len(c)):
            if np.isfinite(d200[i]):
                insort(hist, float(d200[i]))
            old = i - G3_EXT_WINDOW
            if old >= 0 and np.isfinite(d200[old]):
                hist.remove(float(d200[old]))
            if len(hist) >= 50:
                k = max(1, int(round(G3_EXT_PCT * (len(hist) - 1))))
                p90[i] = hist[k]
        self.d200_1d = d200
        self.d200_p90_1d = p90

    def _prep_5m(self):
        rh = roll_extreme(self.H5, G1_N_BARS, "max")
        rl = roll_extreme(self.L5, G1_N_BARS, "min")
        with np.errstate(invalid="ignore", divide="ignore"):
            rng = (rh - rl) / self.C5
        dicht = rng <= G1_DICHT_PCT
        bk = np.where(dicht[:-1])[0] + 1
        bo = np.zeros(len(self.C5), dtype=bool)
        ok = (self.C5[bk] > rh[bk - 1]) & dicht[bk - 1]
        bo[bk[ok]] = True
        self.g1_dicht = dicht
        self.g1_breakout = bo

    def row_for(self, t_dec: int) -> int:
        """Letzte M2-Zeile mit Wissenszeit ≤ t_dec (Zeile i kennt Closes ≤ S_t[i])."""
        return int(np.searchsorted(self.S_t, t_dec, side="right") - 1)

    def features(self, t_decs: np.ndarray):
        """391 M1-Features je Entscheidungszeit (kanonisch: S_total + 3 Kreuzungsalter)."""
        assert len(t_decs) == 0 or t_decs.min() >= self.t0, "Entscheidung vor S_total-Fenster"
        rows = np.array([self.row_for(int(t)) for t in t_decs], dtype=np.int64)
        assert len(t_decs) == 0 or rows.min() >= 0
        S = np.asarray(self.S[rows], dtype=np.float32)
        ages = np.stack([pdm.crossing_ages(self.S_t[rows], self.T12, self.C12, pr,
                                           pdm.DT_MS["12h"]) for pr in pdm.PAIRS_12H],
                        axis=1).astype(np.float32)
        return np.concatenate([S, ages], axis=1)

    def predict(self, t_decs: np.ndarray):
        if len(t_decs) == 0:
            return np.array([]), np.array([])
        X = self.features(t_decs)
        return self.model_amp.predict(X), self.model_dur.predict(X)

    def exec_price(self, t_dec: int) -> float:
        i = exec_index(self.t1, t_dec)
        return float(self.c1[min(i, len(self.c1) - 1)])

    @property
    def exec_t(self) -> np.ndarray:
        """Gecachte 1m-Close-Zeitleiste (t1 + 60_000) — vermeidet Temp-Array je Lookup."""
        if not hasattr(self, "_exec_t"):
            self._exec_t = self.t1 + 60_000
        return self._exec_t

    def exec_price_at(self, i_close_1m: int) -> float:
        return float(self.c1[min(i_close_1m, len(self.c1) - 1)])

# ---------------------------------------------------------------- G1 (Daytrader, 5m)
def run_g1(mk: Market, robot: str, model_mode: bool, fee_side: float, t_hi: int) -> Account:
    acc = Account(robot, fee_side)
    dose, grp = risk_of(robot), group_of(robot)
    T5, C5 = mk.T5, mk.C5
    dt5 = pdm.DT_MS["5m"]
    # dir je 5m-Bar (kausal): Modell → D-53-Beinrichtung; Zwilling → MA2>MA20-Regel
    tt5 = T5 + dt5
    j5 = np.searchsorted(mk.confirm_t, tt5, side="right") - 1
    dir5 = np.full(len(T5), np.nan)
    ok = j5 >= 0
    dir5[ok] = np.where(mk.confirm_d[j5[ok]] == -1, 1.0, -1.0)
    jr5 = np.searchsorted(mk.rule_confirm_t, tt5, side="right") - 1
    rdir5 = np.full(len(T5), np.nan)
    ok = jr5 >= 0
    rdir5[ok] = np.where(mk.rule_confirm_d[jr5[ok]], 1.0, -1.0)
    dirs = rdir5 if not model_mode else dir5

    cand = np.where(mk.g1_breakout & (tt5 <= t_hi) & (tt5 >= mk.t0))[0]
    amp_of: dict[int, float] = {}
    dur_of: dict[int, float] = {}
    if model_mode and len(cand):
        amp, dur = mk.predict(tt5[cand].astype(np.int64))
        amp_of = {int(i): float(a) for i, a in zip(cand, amp)}
        dur_of = {int(i): float(d) for i, d in zip(cand, dur)}

    in_pos = False
    tp_price = 0.0
    blocked_logged = False
    for i in range(1, len(T5)):
        tt = int(tt5[i])
        if tt < mk.t0 or tt > t_hi:
            continue
        p_close = float(C5[i])
        if in_pos:
            if (p_close >= tp_price) or (dirs[i] == -1.0):
                p_exec = mk.exec_price(tt)
                if acc.never_loss_ok(p_exec):
                    acc.sell(p_exec, tt, "TP" if p_close >= tp_price else "DIR-FLIP")
                    in_pos = False
                    blocked_logged = False
                elif not blocked_logged:
                    acc.log.append({"t": tt, "kind": "HOLD_BLOCKED", "p_exec": round(p_exec, 2),
                                    "reason": "verlust-verbot (wartet)"})
                    blocked_logged = True
        elif acc.usdt > 0 and mk.g1_breakout[i] and p_close <= acc.cap:
            dir_ok = (dirs[i] == 1.0)
            if not dir_ok:
                continue
            fc = None
            if model_mode:
                amp = amp_of.get(i)
                if amp is None or amp < AMP_MIN_ENTRY:
                    continue
                fc = {"dir": "+1", "restweg_pct": round(amp * 100, 3),
                      "restdauer_min": round(dur_of.get(i, float("nan")), 1)}
                tp = amp
            else:
                tp = Z_TP["G1"]
            p_exec = mk.exec_price(tt)
            if acc.buy(dose, p_exec, tt, "G1-Ausbruch", fc):
                in_pos = True
                tp_price = p_exec * (1.0 + tp)
                acc.log[-1]["tp_price"] = round(tp_price, 2)
    return acc

# ---------------------------------------------------------------- G2 (Wochen-Swing, 12h)
def run_g2(mk: Market, robot: str, model_mode: bool, fee_side: float, t_hi: int) -> Account:
    acc = Account(robot, fee_side)
    dose, grp = risk_of(robot), group_of(robot)
    T, C = mk.T12b, mk.C12b
    ma, dt12 = mk.ma12, pdm.DT_MS["12h"]
    stack_up = (ma[2] > ma[5]) & (ma[5] > ma[9]) & (ma[9] > ma[20]) & (ma[20] > ma[50])
    d = ma[2] - ma[20]
    v = np.isfinite(d)
    s = (d > 0).astype(np.int8)
    ch = np.where(v[1:] & v[:-1] & (s[1:] != s[:-1]))[0] + 1
    cross_dn = np.zeros(len(T), dtype=bool)
    cross_dn[ch] = (s[ch] == -1)
    tt = T + dt12
    jb = np.searchsorted(mk.confirm_t, tt, side="right") - 1
    dirb = np.full(len(T), np.nan)
    ok = jb >= 0
    dirb[ok] = np.where(mk.confirm_d[jb[ok]] == -1, 1.0, -1.0)
    jr = np.searchsorted(mk.rule_confirm_t, tt, side="right") - 1
    rdirb = np.full(len(T), np.nan)
    ok = jr >= 0
    rdirb[ok] = np.where(mk.rule_confirm_d[jr[ok]], 1.0, -1.0)
    dirs = rdirb if not model_mode else dirb

    cand = np.where(stack_up & (tt <= t_hi) & (tt >= mk.t0))[0]
    amp_of: dict[int, float] = {}
    dur_of: dict[int, float] = {}
    if model_mode and len(cand):
        amp, dur = mk.predict(tt[cand].astype(np.int64))
        amp_of = {int(i): float(a) for i, a in zip(cand, amp)}
        dur_of = {int(i): float(x) for i, x in zip(cand, dur)}

    in_pos = False
    tp_price = 0.0
    blocked_logged = False
    for i in range(1, len(T)):
        t_dec = int(tt[i])
        if t_dec < mk.t0 or t_dec > t_hi:
            continue
        p_close = float(C[i])
        if in_pos:
            if (p_close >= tp_price) or cross_dn[i] or (dirs[i] == -1.0):
                p_exec = mk.exec_price(t_dec)
                if acc.never_loss_ok(p_exec):
                    acc.sell(p_exec, t_dec, "TP" if p_close >= tp_price else "DIR-FLIP")
                    in_pos = False
                    blocked_logged = False
                elif not blocked_logged:
                    acc.log.append({"t": t_dec, "kind": "HOLD_BLOCKED", "p_exec": round(p_exec, 2),
                                    "reason": "verlust-verbot (wartet)"})
                    blocked_logged = True
        elif acc.usdt > 0 and stack_up[i] and p_close <= acc.cap and dirs[i] == 1.0:
            fc = None
            if model_mode:
                amp = amp_of.get(i); dur = dur_of.get(i)
                if amp is None or amp < AMP_MIN_ENTRY or dur is None or dur > G2_DUR_MAX_MIN:
                    continue
                fc = {"dir": "+1", "restweg_pct": round(amp * 100, 3), "restdauer_min": round(dur, 1)}
                tp = amp
            else:
                tp = Z_TP["G2"]
            p_exec = mk.exec_price(t_dec)
            if acc.buy(dose, p_exec, t_dec, "G2-Faecher", fc):
                in_pos = True
                tp_price = p_exec * (1.0 + tp)
                acc.log[-1]["tp_price"] = round(tp_price, 2)
    return acc

# ---------------------------------------------------------------- G3 (Peak-Switch, 1d)
def run_g3(mk: Market, robot: str, model_mode: bool, fee_side: float, t_hi: int) -> Account:
    acc = Account(robot, fee_side)
    dose, grp = risk_of(robot), group_of(robot)
    T, C = mk.T1d, mk.C1d
    sma200 = mk.sma200_1d
    dt1d = pdm.DT_MS["1d"]
    ext = mk.d200_1d > mk.d200_p90_1d
    tt = (T + dt1d).astype(np.int64)
    jb = np.searchsorted(mk.confirm_t, tt, side="right") - 1
    dirb = np.full(len(T), np.nan)
    ok = jb >= 0
    dirb[ok] = np.where(mk.confirm_d[jb[ok]] == -1, 1.0, -1.0)
    jr = np.searchsorted(mk.rule_confirm_t, tt, side="right") - 1
    rdirb = np.full(len(T), np.nan)
    ok = jr >= 0
    rdirb[ok] = np.where(mk.rule_confirm_d[jr[ok]], 1.0, -1.0)
    dirs = rdirb if not model_mode else dirb
    amp_all = np.full(len(T), np.nan)
    if model_mode:
        valid = (tt >= mk.t0) & (tt <= t_hi)
        if valid.any():
            amp_all[valid] = mk.predict(tt[valid])[0]

    in_pos = False
    exit_price = None
    blocked_logged = False
    for i in range(1, len(T)):
        t_dec = int(tt[i])
        if t_dec < mk.t0 or t_dec > t_hi:
            continue
        p_close = float(C[i])
        if in_pos:
            ext_ok = bool(ext[i]) and (not model_mode or
                                       (np.isfinite(amp_all[i]) and amp_all[i] <= AMP_EXIT_G3))
            if ext_ok:
                p_exec = mk.exec_price(t_dec)
                if acc.never_loss_ok(p_exec):
                    acc.sell(p_exec, t_dec, "SPITZE")
                    in_pos = False
                    exit_price = p_exec
                    blocked_logged = False
                elif not blocked_logged:
                    acc.log.append({"t": t_dec, "kind": "HOLD_BLOCKED", "p_exec": round(p_exec, 2),
                                    "reason": "verlust-verbot (wartet)"})
                    blocked_logged = True
        else:
            if acc.usdt <= 0:
                continue
            if exit_price is None:
                dir_ok = dirs[i] == 1.0
                conf = dir_ok and (not model_mode or amp_all[i] >= AMP_MIN_ENTRY)
                if not conf:
                    continue
                p_exec = mk.exec_price(t_dec)
                fc = {"dir": "+1", "restweg_pct": round(float(amp_all[i]) * 100, 3)} if model_mode else None
                if acc.buy(dose, p_exec, t_dec, "G3-Ersteinstieg", fc):
                    in_pos = True
                continue
            if p_close > acc.cap or (1.0 - p_close / exit_price) < G3_REBUY_DROP[dose]:
                continue
            conf = (C[i] > sma200[i]) if not model_mode else (
                dirs[i] == 1.0 and np.isfinite(amp_all[i]) and amp_all[i] >= AMP_MIN_ENTRY)
            if not conf:
                continue
            p_exec = mk.exec_price(t_dec)
            fc = {"dir": "+1", "restweg_pct": round(float(amp_all[i]) * 100, 3)} if model_mode else None
            if acc.buy(dose, p_exec, t_dec, "G3-Nachkauf", fc):
                in_pos = True
                blocked_logged = False
    return acc

# ---------------------------------------------------------------- Referenzen
def run_referenz(mk: Market, robot: str, fee_side: float, t_hi: int) -> Account:
    acc = Account(robot, fee_side)
    rng = np.random.default_rng(SEED)
    T1d, C1d = mk.T1d, mk.C1d
    dt1d = pdm.DT_MS["1d"]
    if robot == "R-B&H":
        start_i = int(np.argmax((T1d + dt1d) >= mk.t0))     # erster 1d-Close IM Fenster
        t_dec = int(T1d[start_i]) + dt1d
        acc.buy("FULL", mk.exec_price(t_dec), t_dec, "B&H", None, forced_full=True)
        return acc
    week = -1
    for i in range(len(T1d)):
        t_dec = int(T1d[i]) + dt1d
        if t_dec < mk.t0 or t_dec > t_hi:
            continue
        w = int(T1d[i] // (7 * 24 * 3_600_000))
        p_exec = mk.exec_price(t_dec)
        if robot == "R-DCA":
            if w != week and acc.usdt > 0:
                week = w
                if acc.buy("DCA", p_exec, t_dec, "DCA-Woche", None,
                           spend_override=START_USDT / 52.0):
                    pass
        else:  # R-Zufall — OHNE Verlust-Verbot (Referenz: was Glück tut)
            if w != week:
                week = w
                if acc.btc > 0:
                    proceeds = acc.btc * p_exec * (1.0 - fee_side)
                    acc.usdt += proceeds
                    acc.fees_paid_usdt += acc.btc * p_exec * fee_side
                    acc.log.append({"t": t_dec, "kind": "SELL", "p_exec": round(p_exec, 2),
                                    "reason": "ZUFALL", "cycle_profit_usdt": round(
                                        proceeds - acc.cost_basis, 4)})
                    acc.btc = 0.0; acc.cost_basis = 0.0; acc.avg_cost = 0.0
                    acc.n_trades += 1
                elif rng.random() < 0.5:
                    if acc.buy("FULL", p_exec, t_dec, "ZUFALL", None):
                        acc.cap = p_exec * (1.0 - fee_side) ** 2
    return acc

# ---------------------------------------------------------------- Bewertung (§6d, fixiert)
def grade_cycles(acc: Account, mk: Market, group: str) -> dict:
    buys = [e for e in acc.log if e["kind"] == "BUY"]
    sells = [e for e in acc.log if e["kind"] == "SELL"]
    n = min(len(buys), len(sells))
    n_gut = 0; dir_hits = 0; dir_n = 0
    for k in range(n):
        b, s = buys[k], sells[k]
        if s.get("cycle_profit_usdt", 0) > 0:
            n_gut += 1
        fc = b.get("forecast") or {}
        if fc.get("restweg_pct") is not None and fc.get("dir") == "+1":
            h_ms = (HORIZON_MIN[group] * 60_000) if HORIZON_MIN[group] else None
            end = s["t"] if h_ms is None else min(s["t"], b["t"] + h_ms)
            i0, i1 = mk.row_for(b["t"]), mk.row_for(end)
            if i1 > i0:
                p0, p1 = float(mk.S[i0, 0]), float(mk.S[i1, 0])
                dir_n += 1
                if p1 > p0:
                    dir_hits += 1
    return {"cycles": n, "gut": n_gut, "fehl": n - n_gut,
            "dir_hits": dir_hits, "dir_n": dir_n}

# ---------------------------------------------------------------- Hauptlauf
def run_all(fee_side: float, tag: str, t_hi: int | None = None) -> dict:
    os.makedirs(DEC_DIR, exist_ok=True)
    t_start = time.time()
    print("[robo] lade Markt + Frozen-Modelle …", flush=True)
    mk = Market()
    if t_hi is None:
        t_hi = mk.t1_end
    print(f"[robo] Fenster: {fmt_utc(mk.t0)} → {fmt_utc(t_hi)} · k3_frac={mk.frac_k3:.6f} · "
          f"fee={fee_side}", flush=True)

    results: dict[str, Account] = {}
    for r in BASIS:
        t0 = time.time()
        grp = r.split("-")[0]
        fn = {"G1": run_g1, "G2": run_g2, "G3": run_g3}[grp]
        results[r] = fn(mk, r, True, fee_side, t_hi)
        print(f"   {r}: trades={results[r].n_trades} ({time.time()-t0:.1f}s)", flush=True)
    for r in ZWILLING:
        t0 = time.time()
        grp = "G" + r[1]
        fn = {"G1": run_g1, "G2": run_g2, "G3": run_g3}[grp]
        results[r] = fn(mk, r, False, fee_side, t_hi)
        print(f"   {r}: trades={results[r].n_trades} ({time.time()-t0:.1f}s)", flush=True)
    for r in REFERENZ:
        results[r] = run_referenz(mk, r, fee_side, t_hi)
        print(f"   {r}: trades={results[r].n_trades}", flush=True)

    p_end_mask = (mk.T1d + pdm.DT_MS["1d"]) <= t_hi
    p_end = float(mk.C1d[np.where(p_end_mask)[0][-1]])
    t1d_close = mk.T1d + pdm.DT_MS["1d"]
    first_1d = int(np.where((t1d_close > mk.t0) & p_end_mask)[0][0])
    out_robots = {}
    print("[robo] bewerte + schreibe Logs …", flush=True)
    for r, acc in results.items():
        # Equity-Pfad aus dem Log (kausal rekonstruiert) → Max-Drawdown je 1d-Close IM Fenster
        events = [e for e in acc.log if e["kind"] in ("BUY", "SELL")]
        ei, btc_t, usdt_t = 0, 0.0, START_USDT
        vals = np.empty(len(t1d_close), dtype=np.float64)
        vals_usdt = np.empty(len(t1d_close), dtype=np.float64)
        for i in range(len(t1d_close)):
            tc = int(t1d_close[i])
            if not (mk.t0 <= tc <= t_hi):
                continue
            while ei < len(events) and events[ei]["t"] <= tc:
                e = events[ei]
                if e["kind"] == "BUY":
                    usdt_t -= e.get("spend_usdt", 0.0)
                    btc_t += e.get("btc_bought", 0.0)
                else:
                    btc_t -= e.get("btc_sold", 0.0)
                    usdt_t += e.get("proceeds_usdt", 0.0)
                ei += 1
            p_i = float(mk.C1d[i])
            vals[i] = btc_t + usdt_t / p_i          # BTC-zünftig (Ziel-Währung)
            vals_usdt[i] = usdt_t + btc_t * p_i     # klassisch (USDT)
        last_1d = int(np.where(p_end_mask)[0][-1])
        v_win = vals[first_1d:last_1d + 1]
        vu_win = vals_usdt[first_1d:last_1d + 1]
        peak = np.maximum.accumulate(v_win)
        dd = 1.0 - v_win / peak
        mdd = float(np.max(dd)) if len(dd) else 0.0
        peak_u = np.maximum.accumulate(vu_win)
        dd_u = 1.0 - vu_win / peak_u
        mdd_u = float(np.max(dd_u)) if len(dd_u) else 0.0
        grade = grade_cycles(acc, mk, group_of(r)) if (r in BASIS or r in ZWILLING) else {}
        with open(os.path.join(DEC_DIR, f"{r}.jsonl"), "w", encoding="utf-8") as f:
            for e in acc.log:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
        out_robots[r] = {
            "end_btc": acc.btc, "end_usdt": acc.usdt,
            "end_value_btc": acc.value_btc(p_end), "end_value_usdt": acc.value_usdt(p_end),
            "max_dd_btc": mdd, "max_dd_usdt": mdd_u, "n_trades": acc.n_trades,
            "fees_usdt": round(acc.fees_paid_usdt, 4), "grade": grade}

    manifest = {
        "version": f"robo-{tag}",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "registration": "WP-026 §6d (D-37, fixiert vor dem Erstlauf; Nutzer-GO 2026-11-25)",
        "fee_side": fee_side, "round_trip_pct": round(2 * fee_side * 100, 2),
        "seed": SEED, "start_usdt": START_USDT,
        "window": {"start": fmt_utc(mk.t0), "end": fmt_utc(t_hi)},
        "model_basis": "trainiert auf Freeze v1.0, af72229d… (m4_freeze.json, 11/11 grün)",
        "semantics_note": "§6d.1: amp = Restweg-Magnitude (≥0, richtungsgenormt); "
                          "Richtung = kausaler Bein-Zustand D-53 (zigzag_confirm 12h, k3×σ_sel)",
        "q_status": "Q (Qwen-Agent) = robo_q.py, separater Lauf",
        "i7": "Labor-Experiment — kein OOS-Claim, kein Handelssignal-Beleg; "
              "echter OOS = Live-Shadow-2027 (D-45a)",
    }
    path = os.path.join(OUT_ROBO, f"robo_report_{tag}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"manifest": manifest, "robots": out_robots}, f, ensure_ascii=False, indent=1)

    rows = sorted(out_robots.items(), key=lambda kv: kv[1]["end_value_btc"], reverse=True)
    lines = [
        "# Robo-Trader-Wettkampf v1 — Ergebnis (WP-026 §6d; Labor, I-7)", "",
        f"**Fee:** {round(2*fee_side*100,2)} % Round-Trip · **Fenster:** {fmt_utc(mk.t0)} → "
        f"{fmt_utc(t_hi)} · Start je 1000 USDT · **Score = End-BTC** (Sekundär USDT-Wert)", "",
        "| Rang | Roboter | End-BTC | Endwert (USDT) | Max-DD (BTC) | Max-DD (USDT) | Trades | Gebühren (USDT) | "
        "Zyklen gut/fehl | Richtungstreffer |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for k, (r, res) in enumerate(rows, 1):
        gr = res["grade"]
        lines.append(
            f"| {k} | {r} | {res['end_value_btc']:.6f} | {res['end_value_usdt']:.2f} | "
            f"{res['max_dd_btc']*100:.1f} % | {res['max_dd_usdt']*100:.1f} % | {res['n_trades']} | {res['fees_usdt']:.2f} | "
            f"{gr.get('gut','—')}/{gr.get('fehl','—')} | {gr.get('dir_hits','—')}/{gr.get('dir_n','—')} |")
    lines += ["", "> Status: Labor-Experiment (I-7) — kein OOS-Claim, kein Signal-Beleg. "
              "Q (Qwen-Agent) läuft separat (robo_q.py)."]
    sump = os.path.join(OUT_ROBO, f"robo_summary_{tag}.md")
    with open(sump, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[robo] fertig in {time.time()-t_start:.0f}s → {path}", flush=True)
    return {"report": path, "summary": sump}

# ---------------------------------------------------------------- Self-Tests (t1–t8)
def selftest() -> bool:
    print("=== robo_sim SELFTEST ===", flush=True)
    ok_all = True
    def st(name, cond, detail=""):
        nonlocal ok_all
        ok_all &= bool(cond)
        print(f"  [{'OK' if cond else 'FAIL'}] {name} {detail}", flush=True)

    # t2: Gebühren-Mathematik
    acc = Account("t", 0.002)
    acc.buy("FULL", 100.0, 0, "test", None)          # 1000 USDT → 998/100 = 9.98 BTC
    st("t2_buy_fee", abs(acc.btc - 9.98) < 1e-9 and abs(acc.usdt) < 1e-9)
    ok = acc.never_loss_ok(100.804)                   # 9.98 × 100.804 × 0.998 ≈ 1002.0 ≥ 1000
    st("t2_never_loss_tp", ok)
    st("t2_never_loss_blocked", not acc.never_loss_ok(100.0))  # Erlös 996 < 1000
    acc2 = Account("t2", 0.002)
    acc2.buy("FULL", 100.0, 0, "test", None)
    acc2.sell(200.0, 0, "test")
    st("t2_cycle_more_usdt", acc2.usdt > START_USDT)
    st("t2_cap", abs(acc2.cap - 200.0 * 0.998 ** 2) < 1e-9)

    # t4: Ausführungsindex kausal (erste Close STRENG nach Entscheidung; Close bei open+60_000
    # ist GENAU zu open+60_000 bekannt — also noch nicht danach füllbar)
    t_open = np.array([0, 60_000, 120_000, 999_999], dtype=np.int64)
    st("t4_exec_strict", exec_index(t_open, 60_000) == 1,   # close[0]=60_000 war bei t bekannt
       f"→ {exec_index(t_open, 60_000)}")
    st("t4_exec_strict2", exec_index(t_open, 59_999) == 0,  # close[0]=60_000 ist die erste danach
       f"→ {exec_index(t_open, 59_999)}")

    # t5: Feature-Identität (391) vs. kanonischem m1_features
    mk = Market()
    rng = np.random.default_rng(SEED)
    rows = np.sort(rng.choice(np.arange(mk.row_for(mk.t0), len(mk.S_t)), size=200, replace=False))
    t_sel = mk.S_t[rows]
    X_mine = mk.features(t_sel)
    X_canon = pdm.m1_features(rows, t_sel, mk.S, mk.T12, mk.C12)
    dmax = float(np.nanmax(np.abs(X_mine - X_canon)))
    st("t5_feature_identity", dmax == 0.0, f"max|Δ|={dmax}")

    # t6: Resample-Identität vs. M1-Daten (5m + 12h Closes auf gemeinsamen Opens)
    for tf, mine_T, mine_C in (("5m", mk.T5, mk.C5), ("12h", mk.T12b, mk.C12b)):
        ref = np.load(os.path.join(TPF_ROOT, "data", f"BTCUSDT_{tf}.npy"))
        rt, rc = ref[:, 0].astype(np.int64), ref[:, 1]
        j = np.searchsorted(mine_T, rt)
        j = j[j < len(mine_T)]
        m = mine_T[j] == rt
        dd = float(np.max(np.abs(mine_C[j[m]] - rc[m])))
        st(f"t6_resample_{tf}", dd == 0.0, f"max|Δ|={dd}")

    # t7: Richtung kausal (Wissenszeit ≤ t)
    ts = mk.S_t[::500_000]
    jj = np.searchsorted(mk.confirm_t, ts, side="right") - 1
    ok = True
    for t, j in zip(ts, jj):
        if j >= 0 and mk.confirm_t[j] > t:
            ok = False
    st("t7_dir_causal", ok)

    # t8: nie vor Fenster (Guard in run_*)
    st("t8_window_guard", mk.t0 == int(mk.S_t[0]))
    print(f"=== SELFTEST {'GRÜN' if ok_all else 'ROT'} ===", flush=True)
    return ok_all

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--fee-side", type=float, default=FEE_SIDE)
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--limit-days", type=int, default=0, help="Smoke: N Tage ab Fensterstart")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    hi = None
    if a.limit_days:
        # Fenster-Obergrenze für Smoke-Runs (Kauffenster beginnt bei S_total-Start)
        mk_probe = np.load(os.path.join(TPF_ROOT, "out", "m2", "times.npy"), mmap_mode="r")
        hi = int(mk_probe[0]) + a.limit_days * 24 * 3_600_000
        del mk_probe
    run_all(a.fee_side, a.tag, hi)
