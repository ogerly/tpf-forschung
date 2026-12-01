#!/usr/bin/env python3
"""M3-2 · Labeling-Suche (TPF) — Protokoll D-24 (VOR dem Lauf fixiert, WP-002, 2026-11-11).

Design (aus WP-002 D-24…D-27, Fenster + Start mit σ-Labels = Nutzer-Freigabe 2026-11-11):
  · 9 σ-Labels: k∈{1,2,3} × H∈{24h=1440, 72h=4320, 168h=10080} 1m-BARS
      Y_t(k,H) = +1, wenn +k·σ_H(t) innerhalb H ZUERST getroffen; −1, wenn −kσ_H(t) zuerst; 0 sonst.
      First-Hit = erste 1m-Bar h∈[1,H] mit P_{t+h}/P_t−1 ≥ +kσ_H(t) (up) bzw. ≤ −kσ_H(t) (down).
      σ_H(t) = std (ddof=1) der letzten 30 H-Window-Returns endend bei t (D-16, identisch M3-1b).
      Konvention: σ_H NaN (Start) oder ≤ 0 (Flat) → Label 0 (gezählt); Zeile ohne volles H-Fenster → ungültig.
  · Features = S_total[:, 1:] (387-d, voller Zustandsraum, alle 9 TFs; Preisspalte 0 ausgeschlossen).
  · Fenster: Selektion 2018-03-01 → 2024-12-31 | Test 2025-01-01 → 2026-11-11 UNANGETASTET, 1× (D-24).
  · Folds: 4 expanding-window (5 zeitliche Chunks, Fold i: train=Chunks<i, val=Chunk i) +
      EXAKTES Embargo in Bar-Raum: Trainings-Zeile t nur, wenn i1[t]+H < i1[Val-Start].
  · Modelle (D-22/D-27, scikit-learn 1.9.1 gepinnt, random_state=42):
      LogisticRegression(C=1.0, max_iter=2000, lbfgs)  +  DecisionTreeClassifier(max_depth=4, min_samples_leaf=100_000).
      Standardisierung pro Fit auf Trainings-Zeilen (Selektion) gefittet, auf Train+Val angewendet.
  · Auswahl (D-21): 18 Konfigurationen NUR auf Selektion; Kriterium = Minimum-Fold-AUC
      (AUC = Mittel aus OvR-AUC_up / OvR-AUC_down); Tie-Break (Δ≤0,005) = höheres Fold-Mittel.
  · OOS (1×, D-24): alle 18 Konfigurationen im selben OOS-Pass (eine Berührung des Testzeitraums;
      Claim NUR für die vorgewählte; übrige = deskriptiv, 18-Tests-Kontext).
  · P&L (D-14): Trade auf Close P_t bei Prediction ≠ 0; Exit = First-Hit-TP (≥ kσ im Trade) ODER Timeout t+H;
      P&L je Trade = |Exit/Entry−1| − 0,4 % Rundtrip.
  · Implementierung (D-28): Features EINMAL in RAM (float32); Label-Berechnung mit Pre-Filter
      (forward_extremes → First-Hit nur auf Zeilen, die sicher treffen) — semantikidentisch zur
      naiven Definition (Self-Test-Äquivalenz); OMP=1 (deterministisch).
  · Determinismus: OMP/OPENBLAS=1, random_state=42, keine sonstigen RNG;
      content_sha256 über den Report (ohne generated_utc/elapsed_s); zwei Läufe müssen identisch sein.
      QUICK-Modus (Env M3_QUICK=1): reduzierte Daten/Folds/H-Grid für Determinismus-Doppellauf (flag quick=true).

Aufruf (aus TPF-Root): WORKING/TOOLS/.venv/bin/python WORKING/TOOLS/m3_labeling.py
Exit 0 = Self-Tests grün.
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "1"      # deterministische BLAS-Reduktionen (MUST vor numpy/sklearn)
os.environ["OPENBLAS_NUM_THREADS"] = "1"
QUICK = os.environ.get("M3_QUICK", "0") == "1"

import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

try:
    import sklearn
    from sklearn.linear_model import LogisticRegression
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.metrics import roc_auc_score
except ImportError:
    sys.exit("scikit-learn fehlt — Aufruf mit WORKING/TOOLS/.venv/bin/python (D-27)")

# Root-Anchor: TOOLS → WORKING → TPF-Root (3 Ebenen hoch — AGENTS.md: Offset prüfen!)
ROOT = Path(__file__).resolve().parent.parent.parent

# ---------------- Protokoll-Konstanten (D-24, fixiert) ----------------
K_GRID = (1, 2, 3) if not QUICK else (1, 2, 3)
H_GRID = (("24h", 1440), ("72h", 4320), ("168h", 10080)) if not QUICK else (("24h", 1440),)
N_WIN = 30                # D-16: 30 H-Window-Returns
FEE = 0.004               # 0,4 % Rundtrip (patternlab-Konvention, D-14)
SEL_START = datetime(2018, 3, 1, tzinfo=timezone.utc).timestamp() * 1000
SEL_END = datetime(2024, 12, 31, 23, 59, 59, tzinfo=timezone.utc).timestamp() * 1000
OOS_START = datetime(2025, 1, 1, tzinfo=timezone.utc).timestamp() * 1000
OOS_END = datetime(2026, 11, 11, 23, 59, 59, tzinfo=timezone.utc).timestamp() * 1000
N_CHUNKS = 3 if QUICK else 5   # → 2 bzw. 4 expanding-window-Folds
ROW_STRIDE = 8 if QUICK else 1  # QUICK: deterministische Zeilen-Untermenge (nur für Doppellauf-Check)
RANDOM_STATE = 42         # D-22/D-27
TREE_DEPTH = 4
TREE_MIN_LEAF = 100_000   # „hoch" (D-22)
LOG_C = 1.0
LOG_MAX_ITER = 2000 if not QUICK else 300
TIE_BREAK_PP = 0.005      # D-24: Tie-Break-Schwelle

# Label-Kodierung für sklearn (klassen-sorted [0,1,2]):
Y_NONE, Y_UP, Y_DOWN = 0, 1, 2


def _f(x) -> float | None:
    """JSON-sichere Float (None bleibt None)."""
    if x is None:
        return None
    x = float(x)
    return None if (np.isnan(x) or np.isinf(x)) else x


def iso(ms) -> str:
    return datetime.fromtimestamp(int(ms) / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------- Kerne (Semantik = M3-1b, D-16) ----------------

def sigma_h_returns(c1m: np.ndarray, iF: np.ndarray, bars: int, n_win: int = N_WIN, budget_mb: int = 60) -> np.ndarray:
    """σ_H(t) = std (ddof=1) der letzten n_win H-Window-Returns endend bei t (D-16; identisch M3-1b)."""
    n = iF.size
    out = np.full(n, np.nan)
    need = n_win * bars
    chunk = max(100, int(budget_mb * 1_000_000) // ((n_win + 1) * 8))
    for s in range(0, n, chunk):
        i = iF[s:s + chunk]
        ok = i >= need
        pos = np.clip(i[:, None] - np.arange(n_win + 1)[None, :] * bars, 0, c1m.size - 1)
        p = c1m[pos]
        r = p[:, :-1] / p[:, 1:] - 1.0
        out[s:s + chunk] = np.where(ok, r.std(axis=1, ddof=1), np.nan)
    return out


def forward_extremes(c1m: np.ndarray, iF: np.ndarray, bars: int, budget_mb: int = 60) -> tuple[np.ndarray, np.ndarray]:
    """(max_up, min_down) = Max/Min der Closes in (t, t+bars] relativ zu close(t) (identisch M3-1b)."""
    n = iF.size
    mx = np.full(n, np.nan)
    mn = np.full(n, np.nan)
    chunk = max(100, int(budget_mb * 1_000_000) // ((bars + 1) * 8))
    for s in range(0, n, chunk):
        i = iF[s:s + chunk]
        ok = i + bars < c1m.size
        pos = np.clip(i[None, :] + np.arange(1, bars + 1)[:, None], 0, c1m.size - 1)
        win = c1m[pos]
        base = c1m[i]
        mx[s:s + chunk] = np.where(ok, win.max(axis=0) / base - 1.0, np.nan)
        mn[s:s + chunk] = np.where(ok, win.min(axis=0) / base - 1.0, np.nan)
    return mx, mn


INF32 = np.iinfo(np.int32).max


def first_hit(P: np.ndarray, iF: np.ndarray, thr: np.ndarray, H: int, B: int = 256, C: int = 200_000) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """First-Hit (D-24), EINER Schwellwert thr = k·σ (außen pro k aufgerufen):
    up_pos[t]  = ERSTE 1m-Bar h∈[1,H] mit P[iF[t]+h]/P[iF[t]]−1 ≥ +thr[t] (oder INF32)
    down_pos[t] = ERSTE 1m-Bar h∈[1,H] mit P[iF[t]+h]/P[iF[t]]−1 ≤ −thr[t] (oder INF32)
    label[t] = +1 (up-zuerst), −1 (down-zuerst), 0 (kein Hit ODER thr≤0/NaN-Konvention, D-24).

    WICHTIG: die beiden Seiten werden UNABHÄNGIG gesucht (eine Seite bleibt offen, bis sie
    getroffen ist — auch wenn die andere Seite früher getroffen hat; für P&L-Exit nötig).
    Zeilen mit iF[t]+H ≥ len(P) (abgeschnittenes Fenster) bleiben ohne Hit → label 0 (valid=False).
    Deterministisch (keine RNG), exakt.

    Implementierung: h-Chunks (B) × Zeilen-Chunks (C); Running-Max/Min pro Zeile wird über
    Chunks fortgeführt (M(h) monoton steigend → erstes Überschreiten = exakter First-Hit).
    Äquivalenz zur naiven h-Schleife wird per Self-Test (Zufallsdaten + echte Daten) abgesichert.
    """
    n = iF.size
    nP = P.size
    up_pos = np.full(n, INF32, dtype=np.int32)
    down_pos = np.full(n, INF32, dtype=np.int32)
    base_ok = np.isfinite(thr) & (thr > 0)            # Konvention: σ≤0/NaN → nie aktiv (D-24)
    open_u = base_ok.copy()
    open_d = base_ok.copy()
    run_max = np.full(n, -np.inf)                      # max dev über alle verarbeiteten Bars
    run_min = np.full(n, np.inf)                       # min dev über alle verarbeiteten Bars
    for h0 in range(1, H + 1, B):
        if not (open_u.any() or open_d.any()):
            break
        hs = np.arange(h0, min(h0 + B, H + 1), dtype=np.int64)
        for s in range(0, n, C):
            e = min(s + C, n)
            ou = open_u[s:e]
            od = open_d[s:e]
            if not (ou.any() or od.any()):
                continue
            pos = iF[s:e, None] + hs[None, :]          # (c, b)
            avail = pos < nP
            pos_c = np.clip(pos, 0, nP - 1)
            base = P[iF[s:e]][:, None]
            dev = P[pos_c] / base - 1.0                # (c, b)
            dev_up = np.where(avail, dev, -np.inf)
            dev_dn = np.where(avail, dev, np.inf)
            if ou.any():
                # open ⟹ run_max < thr (sonst schon geschlossen) → erstes j mit M≥thr = wahrer First-Hit
                M = np.maximum(np.maximum.accumulate(dev_up, axis=1), run_max[s:e, None])
                hu = M >= thr[s:e, None]
                au = hu.any(axis=1) & ou
                if au.any():
                    ii = np.nonzero(au)[0]
                    up_pos[s + ii] = (h0 + np.argmax(hu[ii], axis=1)).astype(np.int32)
                    open_u[s + ii] = False
            if od.any():
                mD = np.minimum(np.minimum.accumulate(dev_dn, axis=1), run_min[s:e, None])
                hd = mD <= -thr[s:e, None]
                ad = hd.any(axis=1) & od
                if ad.any():
                    ii = np.nonzero(ad)[0]
                    down_pos[s + ii] = (h0 + np.argmax(hd[ii], axis=1)).astype(np.int32)
                    open_d[s + ii] = False
            run_max[s:e] = np.maximum(run_max[s:e], dev_up.max(axis=1))
            run_min[s:e] = np.minimum(run_min[s:e], dev_dn.min(axis=1))
    lab = np.zeros(n, dtype=np.int8)
    lab[(up_pos < INF32) & (up_pos <= down_pos)] = 1
    lab[(down_pos < INF32) & (down_pos < up_pos)] = -1
    lab[~base_ok] = 0
    return lab, up_pos, down_pos


def first_hit_naive(P: np.ndarray, iF: np.ndarray, thr: np.ndarray, H: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Referenz-Implementierung (naive h-Schleife) — NUR für Äquivalenz-Self-Tests."""
    n = iF.size
    up_pos = np.full(n, INF32, dtype=np.int32)
    down_pos = np.full(n, INF32, dtype=np.int32)
    base_ok = np.isfinite(thr) & (thr > 0)
    open_u = base_ok.copy()
    open_d = base_ok.copy()
    for h in range(1, H + 1):
        lim = P.size - h
        if lim <= 0:
            break
        if (open_u & (iF < lim)).any():
            idx = np.nonzero(open_u & (iF < lim))[0]
            dev = P[iF[idx] + h] / P[iF[idx]] - 1.0
            hit = dev >= thr[idx]
            if hit.any():
                up_pos[idx[hit]] = h
                open_u[idx[hit]] = False
        if (open_d & (iF < lim)).any():
            idx = np.nonzero(open_d & (iF < lim))[0]
            dev = P[iF[idx] + h] / P[iF[idx]] - 1.0
            hit = dev <= -thr[idx]
            if hit.any():
                down_pos[idx[hit]] = h
                open_d[idx[hit]] = False
    lab = np.zeros(n, dtype=np.int8)
    lab[(up_pos < INF32) & (up_pos <= down_pos)] = 1
    lab[(down_pos < INF32) & (down_pos < up_pos)] = -1
    lab[~base_ok] = 0
    return lab, up_pos, down_pos


# ---------------- Self-Tests (grün, sonst Exception → Exit ≠ 0) ----------------

def selftest() -> list[str]:
    log: list[str] = []

    # 1) first_hit: synthetisch, exakt
    P = np.array([100.0, 100.5, 102.0, 101.0, 99.0, 97.0, 97.5, 98.0, 98.5, 99.0])
    iF = np.array([0])
    thr = np.array([0.015])
    lab, up_pos, down_pos = first_hit(P, iF, thr, 5)
    assert int(lab[0]) == 1 and int(up_pos[0]) == 2 and int(down_pos[0]) == 5, (lab, up_pos, down_pos)
    # down-zuerst (h=2: −1,5 % genau auf Schwelle; up erst h=6 — H=6 nötig für beide Seiten):
    P2 = np.array([100.0, 99.0, 98.5, 97.5, 98.0, 99.0, 102.5, 103.0, 103.5, 104.0])
    lab2, up2, down2 = first_hit(P2, np.array([0]), np.array([0.015]), 6)
    assert int(lab2[0]) == -1 and int(down2[0]) == 2 and int(up2[0]) == 6, (lab2, up2, down2)
    # H=5 (up-h6 außerhalb): down_zuerst, up ohne Hit (INF)
    lab2b, up2b, down2b = first_hit(P2, np.array([0]), np.array([0.015]), 5)
    assert int(lab2b[0]) == -1 and int(down2b[0]) == 2 and int(up2b[0]) == INF32
    # kein Hit:
    lab3, _, _ = first_hit(np.full(6, 100.0) + np.array([0, .2, .3, .2, .1, .0]), np.array([0]), np.array([0.015]), 5)
    assert int(lab3[0]) == 0
    # thr=0-Konvention (σ=0/Flat) → Label 0:
    lab4, up4, down4 = first_hit(P, iF, np.array([0.0]), 5)
    assert int(lab4[0]) == 0 and int(up4[0]) == INF32
    log.append("first_hit: up-zuerst / down-zuerst / kein-Hit / thr=0-Konvention exakt ✓")

    # 1b) first_hit CHUNK vs. NAIVE-Referenz: exakt gleich (Zufalls-Preise, gemischte thr)
    rng = np.random.default_rng(7)
    n_t = 2000
    nP = 6000
    P_rand = np.cumprod(1.0 + rng.normal(0, 0.002, nP)) * 100.0
    iF_r = np.sort(rng.choice(nP - 40, size=n_t, replace=False))
    thr_r = np.abs(rng.normal(0.02, 0.01, n_t))
    thr_r[rng.random(n_t) < 0.05] = 0.0              # σ=0-Konvention mitdrin
    thr_r[3] = np.nan                                 # NaN-Konvention mitdrin
    for Hq in (7, 50, 120):
        l1, u1, d1 = first_hit(P_rand, iF_r, thr_r, Hq, B=13, C=257)   # absichtlich kleine Chunks
        l2, u2, d2 = first_hit_naive(P_rand, iF_r, thr_r, Hq)
        assert np.array_equal(l1, l2) and np.array_equal(u1, u2) and np.array_equal(d1, d2), \
            f"chunk/naive-Divergenz bei H={Hq}"
    log.append("first_hit: chunk == naive-Referenz (3 H-Werte, 2000 Zeilen, σ=0/NaN mitdrin) ✓")

    # 1c) Pre-Filter-Äquivalenz: First-Hit auf Hit-Untermenge == First-Hit auf allen (synthetisch)
    nP2 = 3000
    P3 = np.cumprod(1.0 + rng.normal(0, 0.003, nP2)) * 100.0
    iF3 = np.sort(rng.choice(nP2 - 300, size=1500, replace=False))
    thr3 = np.abs(rng.normal(0.02, 0.01, 1500))
    H3 = 200
    sig3 = np.abs(rng.normal(0.02, 0.01, 1500))
    mx3, mn3 = forward_extremes(P3, iF3, H3)
    hit_rows = np.nonzero(((mx3 >= thr3) | (mn3 <= -thr3)) & np.isfinite(thr3) & (thr3 > 0))[0]
    l_all, u_all, d_all = first_hit(P3, iF3, thr3, H3)
    l_sub, u_sub, d_sub = first_hit(P3, iF3[hit_rows], thr3[hit_rows], H3)
    assert np.array_equal(l_all[hit_rows], l_sub) and np.array_equal(u_all[hit_rows], u_sub) \
        and np.array_equal(d_all[hit_rows], d_sub)
    assert np.all(l_all[~np.isin(np.arange(1500), hit_rows)] == 0)
    log.append("pre-filter: Hit-Untermenge == alle-Zeilen (synthetisch) ✓")

    # 2) σ_H: konstant → 0; Rampen-Fall exakt vs. manuell
    c = np.full(300, 50.0)
    s = sigma_h_returns(c, np.array([299, 250]), 10, 3)
    assert np.all(s == 0.0)
    c2 = np.arange(100.0, 400.0)
    i = 299
    rets = [c2[i - j * 10] / c2[i - (j + 1) * 10] - 1 for j in range(3)]
    s2 = sigma_h_returns(c2, np.array([i]), 10, 3)[0]
    assert abs(s2 - float(np.std(rets, ddof=1))) < 1e-12
    log.append("sigma_h: konstant=0, exakt vs. manuell (ddof=1) ✓")

    # 3) forward_extremes synthetisch
    P4 = np.array([100.0, 101.0, 99.0, 103.0, 97.0, 100.0, 100.0, 100.0, 100.0, 100.0])
    mx, mn = forward_extremes(P4, np.array([0]), 5)
    assert abs(mx[0] - 0.03) < 1e-12 and abs(mn[0] - (-0.03)) < 1e-12
    log.append("forward_extremes: exakt (±3 %) ✓")

    # 3b) Index-Mapping: Vollindizes → Submatrix-Positionen (searchsorted, strikt steigende sel_idx)
    sel_idx_t = np.array([2, 5, 9, 11, 17])
    tr_full = np.array([2, 9, 17])
    pos = np.searchsorted(sel_idx_t, tr_full)
    assert list(pos) == [0, 2, 4], list(pos)
    assert (sel_idx_t[pos] == tr_full).all()
    log.append("index-mapping: Vollindizes → Submatrix-Positionen exakt ✓")

    # 4) Embargo-Logik: Zeile mit iF+H ≥ Val-Start-Bar muss raus
    iF = np.array([100, 200, 300, 400])
    H = 100
    val_start_bar = 350
    kept = iF + H < val_start_bar
    assert list(kept) == [True, True, False, False]
    log.append("embargo: Bar-Raum-Grenze exakt (iF+H < Val-Start) ✓")

    # 5) P&L-Formel exakt
    assert abs((101.0 / 100.0 - 1.0) - FEE - 0.006) < 1e-12     # long 100→101: +1 % − 0,4 %
    # short 100→99: exakt = 1/99 − 0,4 % = 604/99000 = 0,0061010101…
    assert abs((100.0 / 99.0 - 1.0) - FEE - 0.0061010101010101) < 1e-12
    log.append("pnl: long/short mit 0,4 % Rundtrip exakt ✓")

    # 6) Fenster disjunkt
    assert SEL_END < OOS_START
    assert SEL_START < SEL_END and OOS_START < OOS_END
    log.append("fenster: Selektion < OOS, disjunkt ✓")

    # 7) Skala/Endlichkeit
    assert all(t > 0 for _, t in H_GRID) and N_WIN >= 2 and FEE > 0
    log.append("konstanten: H-Grid, N_WIN, FEE plausibel ✓")

    # 8) sklearn deterministisch (gleiche Daten, 2 Fits → gleiche Prädiktion)
    X = np.array([[1.0, 2.0], [2.0, 1.0], [3.0, 3.0], [4.0, 0.5], [5.0, 4.0], [6.0, 5.0],
                  [1.5, 2.5], [2.5, 1.5], [3.5, 3.5], [4.5, 1.0], [5.5, 4.5], [6.5, 5.5]])
    y = np.array([1, 1, 2, 2, 1, 1, 2, 2, 1, 2, 1, 2])
    m1 = LogisticRegression(C=1.0, max_iter=2000, random_state=RANDOM_STATE)
    m2 = LogisticRegression(C=1.0, max_iter=2000, random_state=RANDOM_STATE)
    m1.fit(X, y); m2.fit(X, y)
    assert np.array_equal(m1.predict_proba(X), m2.predict_proba(X))
    t1_ = DecisionTreeClassifier(max_depth=2, min_samples_leaf=2, random_state=RANDOM_STATE)
    t2_ = DecisionTreeClassifier(max_depth=2, min_samples_leaf=2, random_state=RANDOM_STATE)
    t1_.fit(X, y); t2_.fit(X, y)
    assert np.array_equal(t1_.predict_proba(X), t2_.predict_proba(X))
    log.append("sklearn: 2 gleiche Fits → identische Prädiktion (deterministisch) ✓")
    return log


# ---------------- Hauptprogramm ----------------

def main() -> int:
    t0 = time.time()
    selftest_log = selftest()
    print(f"M3-2 · Labeling-Suche start (quick={QUICK}) — Self-Tests: {len(selftest_log)} grün", flush=True)

    # --- Daten laden ---
    d1 = np.load(ROOT / "data" / "BTCUSDT_1m.npy")          # (n1m, 2) float64 [Öffnungszeit ms, Close]
    t1 = d1[:, 0].astype(np.int64)
    c1m = d1[:, 1].astype(np.float64)
    n1m = c1m.size
    times = np.load(ROOT / "out" / "m2" / "times.npy")      # (M,) int64 — Master-Zeilen (1m-Öffnungszeiten)
    S = np.load(ROOT / "out" / "m2" / "S_total.npy", mmap_mode="r")
    M = times.size
    assert S.shape == (M, 388), f"S_total-Shape {S.shape} != ({M}, 388)"

    i1 = np.searchsorted(t1, times, side="right") - 1
    assert (i1 >= 0).all() and (i1 < n1m).all(), "Master-Zeile außerhalb 1m-Daten"
    assert (t1[i1] == times).all(), "Alignierung Master ↔ 1m verletzt"

    # QUICK: deterministische Zeilen-Untermenge (nur für Determinismus-Doppellauf)
    if ROW_STRIDE > 1:
        keep = np.arange(0, M, ROW_STRIDE)
        times_q, i1_q = times[keep], i1[keep]
        S_q = np.ascontiguousarray(S[keep, 1:388]).astype(np.float32)
    else:
        times_q, i1_q = times, i1
        S_q = None

    sel = (times_q >= SEL_START) & (times_q <= SEL_END)
    oos = (times_q >= OOS_START) & (times_q <= OOS_END)
    assert not (sel & oos).any(), "Selektion und OOS überlappen"
    n_sel = int(sel.sum()); n_oos = int(oos.sum())
    assert n_sel > 0 and n_oos > 0

    # --- Features EINMAL in RAM (float32) — D-28 (Random-Access auf /mnt/d ist der Flaschenhals) ---
    if S_q is None:
        print("Features in RAM laden (~7 GB, /mnt/d) …", flush=True)
        X_all = np.ascontiguousarray(S[:, 1:388]).astype(np.float32)   # (M, 387) float32
    else:
        X_all = S_q                                                     # schon RAM (QUICK)
    del S
    Xsel = X_all[sel]                                                   # float32-Kopien (RAM)
    Xoos = X_all[oos]
    del X_all

    # --- Labels + σ (pro H: σ + Extrema; pro k: Pre-Filter → First-Hit auf Hit-Untermenge) ---
    lab_all: dict[tuple[int, int], dict] = {}
    for hname, bars in H_GRID:
        t_h = time.time()
        sig = sigma_h_returns(c1m, i1_q, bars)
        n_nan = int(np.isnan(sig).sum())
        n_zero = int(((sig == 0) & np.isfinite(sig)).sum())
        fwd_mx, fwd_mn = forward_extremes(c1m, i1_q, bars)
        for k in K_GRID:
            thr = k * sig
            valid_base = np.isfinite(sig) & (sig > 0) & (i1_q + bars < n1m)
            # Pre-Filter (D-28): nur Zeilen, die sicher mindestens eine Seite treffen (== valid & label≠0)
            hit_rows = np.nonzero(valid_base & ((fwd_mx >= thr) | (fwd_mn <= -thr)))[0]
            lab_s, up_s, dn_s = (first_hit(c1m, i1_q[hit_rows], thr[hit_rows], bars) if hit_rows.size
                                 else (np.zeros(0, np.int8), np.zeros(0, np.int32), np.zeros(0, np.int32)))
            lab = np.zeros(len(i1_q), dtype=np.int8)
            up_pos = np.full(len(i1_q), INF32, dtype=np.int32)
            down_pos = np.full(len(i1_q), INF32, dtype=np.int32)
            if hit_rows.size:
                lab[hit_rows] = lab_s
                up_pos[hit_rows] = up_s
                down_pos[hit_rows] = dn_s
            valid = valid_base
            yenc = np.where(lab == 1, Y_UP, np.where(lab == -1, Y_DOWN, Y_NONE)).astype(np.int64)
            lab_all[(k, bars)] = {"lab": lab, "up_pos": up_pos, "down_pos": down_pos,
                                  "valid": valid, "y": yenc, "sig_nan": n_nan, "sig_zero": n_zero}
            print(f"  Label k={k} H={hname}: n_hit={hit_rows.size:,} ({hit_rows.size/len(i1_q):.1%}) "
                  f"up={int((lab==1).sum()):,} dn={int((lab==-1).sum()):,}", flush=True)
        cons = {}
        for k in K_GRID:
            thr = k * sig
            ok = np.isfinite(sig) & (sig > 0) & (i1_q + bars < n1m) & np.isfinite(fwd_mx)
            hit = ok & ((fwd_mx >= thr) | (fwd_mn <= -thr))
            lab_hit = ok & (lab_all[(k, bars)]["lab"] != Y_NONE)
            cons[f"k{k}"] = {"p_hit_extremes": _f(hit.sum() / max(1, ok.sum())),
                             "p_label_ne_0": _f(lab_hit.sum() / max(1, ok.sum())),
                             "diff_pp": _f((hit.sum() / max(1, ok.sum()) - lab_hit.sum() / max(1, ok.sum())) * 100)}
        lab_all[("meta", bars)] = {"sig_nan": n_nan, "sig_zero": n_zero, "consistency": cons,
                                   "label_seconds": round(time.time() - t_h, 1)}
        print(f"  H={hname} Labels fertig ({time.time()-t_h:.0f} s)", flush=True)

    # --- Folds (Selektion, N_CHUNKS Chunks → N_CHUNKS−1 Folds; exakt Embargo in Bar-Raum) ---
    sel_idx = np.nonzero(sel)[0]
    bounds = np.linspace(0, n_sel, N_CHUNKS + 1).astype(np.int64)
    chunks = [sel_idx[bounds[i]:bounds[i + 1]] for i in range(N_CHUNKS)]
    assert all(c.size > 0 for c in chunks)

    def folds_for(bars: int) -> list[tuple[np.ndarray, np.ndarray]]:
        out = []
        for i in range(1, N_CHUNKS):
            val = chunks[i]
            train = np.concatenate(chunks[:i])
            vs_bar = int(i1_q[val[0]])
            train = train[i1_q[train] + bars < vs_bar]
            out.append((train, val))
        return out

    def make_model(kind: str):
        if kind == "logistic":
            return LogisticRegression(C=LOG_C, max_iter=LOG_MAX_ITER, random_state=RANDOM_STATE, solver="lbfgs")
        return DecisionTreeClassifier(max_depth=TREE_DEPTH, min_samples_leaf=TREE_MIN_LEAF, random_state=RANDOM_STATE)

    def fit_eval(train: np.ndarray, val: np.ndarray, model, Xtr: np.ndarray, Xva: np.ndarray,
                 ytr: np.ndarray, yval: np.ndarray) -> dict:
        model.fit(Xtr, ytr)
        proba = model.predict_proba(Xva)
        cls = list(model.classes_)
        col = {c: cls.index(c) for c in (Y_NONE, Y_UP, Y_DOWN)}
        auc_up = _f(roc_auc_score((yval == Y_UP).astype(int), proba[:, col[Y_UP]])) if (yval == Y_UP).any() and (yval != Y_UP).any() else None
        auc_dn = _f(roc_auc_score((yval == Y_DOWN).astype(int), proba[:, col[Y_DOWN]])) if (yval == Y_DOWN).any() and (yval != Y_DOWN).any() else None
        auc = _f((auc_up + auc_dn) / 2) if (auc_up is not None and auc_dn is not None) else None
        n_iter_raw = getattr(model, "n_iter_", -1)
        return {"auc_up": auc_up, "auc_down": auc_dn, "auc": auc,
                "n_train": int(train.size), "n_val": int(val.size),
                "base_up": _f(float((yval == Y_UP).mean())), "base_down": _f(float((yval == Y_DOWN).mean())),
                "n_iter_max": int(np.asarray(n_iter_raw).max())}

    def run_config(k: int, bars: int, kind: str, folds: list[tuple[np.ndarray, np.ndarray]]) -> dict:
        L = lab_all[(k, bars)]
        res = {"folds": []}
        for (train, val) in folds:
            tr_full = train[L["valid"][train]]
            va_full = val[L["valid"][val]]
            if tr_full.size < 2 * TREE_MIN_LEAF or va_full.size == 0:
                res["folds"].append({"skip": "zu wenig gültige Zeilen"})
                continue
            # Vollindizes → Positionen in der Selektion-Submatrix (sel_idx ist strikt steigend)
            tr_pos = np.searchsorted(sel_idx, tr_full)
            va_pos = np.searchsorted(sel_idx, va_full)
            # Standardisierung NUR auf Trainings-Zeilen (D-24), in-place float32 (Speicher-schonend)
            Xtr = Xsel[tr_pos]
            Xva = Xsel[va_pos]
            mean = Xtr.mean(axis=0)
            std = np.where(Xtr.std(axis=0) == 0, 1.0, Xtr.std(axis=0))
            Xtr -= mean; Xtr /= std
            Xva -= mean; Xva /= std
            model = make_model(kind)
            res["folds"].append(fit_eval(tr_full, va_full, model, Xtr, Xva, L["y"][tr_full], L["y"][va_full]))
            del Xtr, Xva, model
        aucs = [f["auc"] for f in res["folds"] if f.get("auc") is not None]
        res["auc_mean"] = _f(float(np.mean(aucs))) if aucs else None
        res["auc_std"] = _f(float(np.std(aucs, ddof=0))) if len(aucs) > 1 else 0.0
        res["score_min_auc"] = _f(float(np.min(aucs))) if aucs else None
        return res

    # --- Selektion: 18 Konfigurationen NUR auf Selektions-Folds ---
    print("M3-2 · Selektion (18 Konfigurationen × Folds) …", flush=True)
    sel_res: dict[str, dict] = {}
    for k in K_GRID:
        for hname, bars in H_GRID:
            for kind in ("logistic", "tree"):
                name = f"k{k}_{hname}_{kind}"
                t_c = time.time()
                sel_res[name] = run_config(k, bars, kind, folds_for(bars))
                print(f"  {name:<22} score={sel_res[name]['score_min_auc']} mean={sel_res[name]['auc_mean']} "
                      f"({time.time()-t_c:.0f} s)", flush=True)

    ranked = sorted(
        [(n, r) for n, r in sel_res.items() if r.get("score_min_auc") is not None],
        key=lambda nr: (-(nr[1]["score_min_auc"]), -(nr[1]["auc_mean"] or 0)),
    )
    if len(ranked) >= 2 and ranked[0][1]["score_min_auc"] - ranked[1][1]["score_min_auc"] <= TIE_BREAK_PP:
        a, b = ranked[0], ranked[1]
        if (a[1]["auc_mean"] or 0) < (b[1]["auc_mean"] or 0):
            ranked[0], ranked[1] = b, a
    chosen = ranked[0]

    # --- OOS (1×): alle Konfigurationen im selben Pass; Claim NUR für chosen ---
    oos_idx = np.nonzero(oos)[0]
    print("M3-2 · OOS (1×, 2025-01 → 2026-11) …", flush=True)

    def oos_eval(name: str, k: int, bars: int, kind: str, with_pnl: bool) -> dict:
        L = lab_all[(k, bars)]
        tr_full = sel_idx[L["valid"][sel_idx]]
        va_full = oos_idx[L["valid"][oos_idx]]
        tr_pos = np.searchsorted(sel_idx, tr_full)
        va_pos = np.searchsorted(oos_idx, va_full)
        Xtr = Xsel[tr_pos]
        Xva = Xoos[va_pos]
        mean = Xtr.mean(axis=0)
        std = np.where(Xtr.std(axis=0) == 0, 1.0, Xtr.std(axis=0))
        Xtr -= mean; Xtr /= std
        Xva -= mean; Xva /= std
        model = make_model(kind)
        e = fit_eval(tr_full, va_full, model, Xtr, Xva, L["y"][tr_full], L["y"][va_full])
        if with_pnl:
            proba = model.predict_proba(Xva)
            pred = np.argmax(proba, axis=1)
            i1va = i1_q[va_full]
            pnl_up = np.full(va_full.size, np.nan)
            pnl_dn = np.full(va_full.size, np.nan)
            up_ok = pred == Y_UP
            dn_ok = pred == Y_DOWN
            if up_ok.any():
                j = np.nonzero(up_ok)[0]
                upj = L["up_pos"][va_full][j]
                exit_bar = np.where(upj < INF32, i1va[j] + upj, i1va[j] + bars)
                exit_ok = exit_bar < n1m
                entry = c1m[i1va[j][exit_ok]]
                exitp = c1m[exit_bar[exit_ok]]
                pnl_up[j[exit_ok]] = exitp / entry - 1.0 - FEE
            if dn_ok.any():
                j = np.nonzero(dn_ok)[0]
                dnj = L["down_pos"][va_full][j]
                exit_bar = np.where(dnj < INF32, i1va[j] + dnj, i1va[j] + bars)
                exit_ok = exit_bar < n1m
                entry = c1m[i1va[j][exit_ok]]
                exitp = c1m[exit_bar[exit_ok]]
                pnl_dn[j[exit_ok]] = entry / exitp - 1.0 - FEE
            e["pnl"] = {
                "n_trades_up": int(np.sum(up_ok)), "n_trades_down": int(np.sum(dn_ok)),
                "n_hit_up": int(np.sum(up_ok & (L["up_pos"][va_full] < INF32))) if up_ok.any() else 0,
                "n_hit_down": int(np.sum(dn_ok & (L["down_pos"][va_full] < INF32))) if dn_ok.any() else 0,
                "avg_pnl_up": _f(np.nanmean(pnl_up)) if np.any(~np.isnan(pnl_up)) else None,
                "avg_pnl_down": _f(np.nanmean(pnl_dn)) if np.any(~np.isnan(pnl_dn)) else None,
                "median_pnl_up": _f(np.nanmedian(pnl_up)) if np.any(~np.isnan(pnl_up)) else None,
                "median_pnl_down": _f(np.nanmedian(pnl_dn)) if np.any(~np.isnan(pnl_dn)) else None,
                "sum_pnl_up": _f(np.nansum(pnl_up)) if np.any(~np.isnan(pnl_up)) else None,
                "sum_pnl_down": _f(np.nansum(pnl_dn)) if np.any(~np.isnan(pnl_dn)) else None,
                "fee": FEE,
            }
            ysplit = {}
            for year in (2025, 2026):
                msk = (times_q[va_full] >= datetime(year, 1, 1, tzinfo=timezone.utc).timestamp() * 1000) & \
                      (times_q[va_full] <= datetime(year, 12, 31, 23, 59, 59, tzinfo=timezone.utc).timestamp() * 1000)
                if msk.sum() < 1000:
                    continue
                sub = np.nonzero(msk)[0]
                ysplit[str(year)] = {
                    "n": int(msk.sum()),
                    "avg_pnl_up": _f(np.nanmean(pnl_up[sub])) if np.any(~np.isnan(pnl_up[sub])) else None,
                    "avg_pnl_down": _f(np.nanmean(pnl_dn[sub])) if np.any(~np.isnan(pnl_dn[sub])) else None,
                    "n_trades_up": int(np.sum(up_ok[sub])) if up_ok.any() else 0,
                    "n_trades_down": int(np.sum(dn_ok[sub])) if dn_ok.any() else 0,
                }
            e["pnl"]["by_year"] = ysplit
        del Xtr, Xva, model
        return e

    oos_res: dict[str, dict] = {}
    for name in sel_res:
        k, bars, kind = _parse(name)
        with_pnl = (name == chosen[0])
        t_e = time.time()
        oos_res[name] = oos_eval(name, k, bars, kind, with_pnl)
        print(f"  OOS {name:<22} auc={oos_res[name]['auc']} ({time.time()-t_e:.0f} s)", flush=True)

    # --- Report ---
    def base_stats(k: int, bars: int) -> dict:
        L = lab_all[(k, bars)]
        vs = L["valid"][sel]
        n_v = int(vs.sum())
        lab_sel = L["lab"][sel]
        return {
            "n_valid_selection": n_v,
            "base_up": _f(float((lab_sel[vs] == 1).sum() / max(1, n_v))),
            "base_down": _f(float((lab_sel[vs] == -1).sum() / max(1, n_v))),
            "base_none": _f(float((lab_sel[vs] == 0).sum() / max(1, n_v))),
            "sig_nan_rows": L["sig_nan"], "sig_zero_rows": L["sig_zero"],
            "selfconsistency_hit_vs_label": lab_all[("meta", bars)]["consistency"][f"k{k}"],
        }

    rep = {
        "meta": {
            "phase": "M3-2 Labeling-Suche (TPF)",
            "protocol": "WP-002 D-24 (fixiert vor Lauf, Nutzer-Freigabe 2026-11-11) + D-28 (Implementierung)",
            "script": "WORKING/TOOLS/m3_labeling.py",
            "quick_mode": bool(QUICK),
            "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "elapsed_s": None,
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "sklearn": sklearn.__version__,
            "random_state": RANDOM_STATE,
            "data": {
                "S_total_sha256": sha256(ROOT / "out" / "m2" / "S_total.npy"),
                "times_npy_sha256": sha256(ROOT / "out" / "m2" / "times.npy"),
                "btc_1m_npy_sha256": sha256(ROOT / "data" / "BTCUSDT_1m.npy"),
                "m_span": [iso(times[0]), iso(times[-1])],
                "n_master_rows": int(M), "n_1m_rows": int(n1m), "row_stride": int(ROW_STRIDE),
            },
            "conventions": {
                "label": "Y_t(k,H) = +1 up-First-Hit zuerst, −1 down-First-Hit zuerst, 0 sonst; "
                         "First-Hit = erste 1m-Bar h∈[1,H] mit P_{t+h}/P_t−1 ≥ +kσ_H(t) bzw. ≤ −kσ_H(t)",
                "sigma_H": "D-16: std (ddof=1) der letzten 30 H-Window-Returns endend bei t (identisch M3-1b)",
                "sigma_zero_nan": "σ_H ≤ 0 oder NaN → Label 0 (gezählt); Zeile ohne volles H-Fenster → ungültig (aus Training/OOS)",
                "features": "S_total[:, 1:] = 387-d, voller Zustandsraum, alle 9 TFs (Preisspalte ausgeschlossen)",
                "standardization": "Mean/Std pro Fit auf Trainings-Zeilen (Selektion) gefittet, nie Test-Statistik",
                "folds": f"{N_CHUNKS-1} expanding-window (zeitlich) + exakt Embargo in Bar-Raum (i1[tr]+H < i1[val_start])",
                "selection_criterion": "Minimum-Fold-AUC (AUC = Mittel OvR up/down); Tie-Break ≤0,005 → höheres Fold-Mittel (D-24)",
                "multiple_testing": "alle Konfigurationen; OOS 1× (ein Pass); Claim NUR für vorgewählte; übrige deskriptiv (D-21)",
                "fee": f"{FEE*100:g} % Rundtrip (D-14/patternlab)",
                "tree": f"max_depth={TREE_DEPTH}, min_samples_leaf={TREE_MIN_LEAF}, random_state={RANDOM_STATE}",
                "logistic": f"C={LOG_C}, max_iter={LOG_MAX_ITER}, lbfgs, random_state={RANDOM_STATE}",
                "impl": "D-28: Features in RAM (float32); Labels mit Pre-Filter (forward_extremes → First-Hit auf Hit-Untermenge); "
                        "semantikidentisch (Self-Tests 1b/1c); OMP=1",
            },
            "windows": {
                "selection": [iso(SEL_START), iso(SEL_END)], "n_rows": n_sel,
                "oos": [iso(OOS_START), iso(OOS_END)], "n_rows": n_oos,
            },
            "label_stats": {f"k{k}_{hname}": base_stats(k, bars) for k in K_GRID for hname, bars in H_GRID},
            "label_seconds_by_H": {hname: lab_all[("meta", bars)]["label_seconds"] for hname, _ in H_GRID},
        },
        "selection": {
            "ranking": [
                {"rank": i + 1, "config": n, "score_min_auc": r["score_min_auc"],
                 "auc_mean": r["auc_mean"], "auc_std": r["auc_std"], "folds": r["folds"]}
                for i, (n, r) in enumerate(ranked)
            ],
            "chosen": chosen[0],
        },
        "oos": {
            "note": "1×-Pass über 2025-01 → 2026-11; Claim NUR für die vorgewählte Konfiguration; "
                    f"übrige = deskriptiver {len(sel_res)}-Tests-Kontext (D-21). P&L-Regel: Trade auf P_t, "
                    "Exit First-Hit-TP oder Timeout H, Fee "
                    f"{FEE*100:g} % Rundtrip.",
            "chosen": oos_res[chosen[0]],
            "context_all": {n: {"auc": r["auc"], "auc_up": r["auc_up"], "auc_down": r["auc_down"],
                                "base_up": r["base_up"], "base_down": r["base_down"], "n_val": r["n_val"]}
                            for n, r in oos_res.items()},
        },
        "self_tests": selftest_log,
    }
    rep["meta"]["elapsed_s"] = round(time.time() - t0, 1)

    # content_sha256 über Report OHNE generated_utc/elapsed_s (Determinismus-Check)
    core = json.loads(json.dumps(rep, sort_keys=True, ensure_ascii=False, default=_json_default))
    core["meta"].pop("generated_utc", None)
    core["meta"]["elapsed_s"] = None
    core["meta"]["label_seconds_by_H"] = None   # Wand-Clock-Timing = Metrik, kein Content (Determinismus-Check)
    rep["content_sha256"] = hashlib.sha256(
        json.dumps(core, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

    out = ROOT / "out" / "m3" / "m3_labeling_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1, sort_keys=True)

    ch = chosen[0]
    c = oos_res[ch]
    print(f"\nM3-2 fertig ({rep['meta']['elapsed_s']} s) — Self-Tests: {len(selftest_log)}/{len(selftest_log)} grün")
    print(f"  Gewählt (Selektion, Min-Fold-AUC): {ch} — score={sel_res[ch]['score_min_auc']}")
    print(f"  OOS: AUC={c['auc']} (up={c['auc_up']}, down={c['auc_down']}), Base up/dn={c['base_up']}/{c['base_down']}")
    if "pnl" in c:
        p = c["pnl"]
        print(f"  P&L (nach {FEE*100:g} %): up n={p['n_trades_up']} Ø={p['avg_pnl_up']} | dn n={p['n_trades_down']} Ø={p['avg_pnl_down']}")
    print(f"  Report: {out}")
    return 0


def _parse(name: str) -> tuple[int, int, str]:
    k, hname, kind = name.rsplit("_", 2)
    bars = dict(H_GRID)[hname]
    return int(k.lstrip("k")), bars, kind


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


if __name__ == "__main__":
    sys.exit(main())
