#!/usr/bin/env python3
"""M3-1b — Explorative Analyse, KORRIGIERTES Design (TPF-WP-002, Decisions D-11…D-14).

Setzt die Claude.ai-Review (2026-11-11) von M3-1 ein — alle 5 Kernpunkte bestätigt:
  C · Selektions-/Outcome-Überlappung (Selektionsfenster ⊂ Outcome-Fenster), teils
      tautologes "failure", überlappende Events + Label-Bug ("r72h" = 24 h)
    → C′: Gruppenbildung am Entscheidungspunkt t* = t+N (NUR Info bis t*), Outcome ab t*
      (72 h = 4320 1m-Bars), Event-Dedup ≥ 24 h, Basisrate immer mitausgeben. (D-11)
  B · absolutes C = Messfehler (skaliert mit Volatilität), einseitiges Ziel (+5 %/72 h)
    → B′: relative Maße (C/σ, C-Perzentil ~500 Bars, ΔC 8/21/55, Annäherung an MA200),
      SYMMETRISCHES Ziel |Bewegung| ≥ k·σ24h·sqrt(H/24h), k ∈ {1,2,3}, H ∈ {24 h, 72 h, 168 h},
      Richtung getrennt (up/down), Basisrate je (k,H) immer. (D-12)
  A · Gleichzeit-Korrelation ≠ D-10-Beleg (Medians ≈ 0)
    → A′: Lead-Lag-Test corr(1m d_k(t), 15m d_k(t+Δ)), Δ ∈ {0 … 24 h}, mit Autokorrelations-Kontrolle
      (Nutzer-Gegenlesen 2026-11-11): „führt an" NUR gerechtfertigt, wo cross(Δ) > auto(Δ);
      steigende Korrelation ohne Peak = Persistenz/überlappende MA-Fenster (15m d20 = MA20 = 5 h), kein Lead.
  D · 7/10 positiv ohne Basisrate (≈ 55 % positive 7-Tage-Fenster) = nichts wert
    → D′: Basisraten (r24h = 1440, r72h = 4320, r7d = 10080 1m-Bars) + Top-10 nur gegen Basis.
Nutzer-Dynamik U-1…U-6 (WP-002) operationalisiert: U-3 = Bruch-vs-Re-Kompression-Übergang.

Konventionen (Session 2026-11-11, in Report dokumentiert):
  σ_H(t) = std (ddof=1) der letzten 30 H-Window-Returns endend bei t — realisierte Vol
           DES HORIZONTS H (H = 24 h/72 h/168 h; 1 H-Return = close(t+H)/close(t)−1).
  Schwellwert(k,H) = k · σ_H(t)   [k × typische Bewegung des Horizonts]
  C/σ: σ = std der letzten 96 TF-Bar-Returns (TF-eigene Bar-Returns, spec D-12).
  C-Perzentil: C(t) als Anteil der letzten 500 TF-Bars ≤ C(t).
  Annäherung an MA200: min/max von |d_k| über k ∈ {5, 20, 50, 100} (d200 ≡ 0 ausgeschlossen).
  U-3 verdichtet: C-Perzentil (TF, 500 Bars) < 0.25 (unteres Quartil — Perzentil-Skala = Anteil 0…1!);
             Bruch: |Bewegung| ≥ 1·σ_72h innerhalb 72 h (k=1, H=72h, beide Richtungen);
             Re-Kompression: C-Perzentil (15m) bei t+72h < 0.25 UND kein Bruch.

Nur numpy. Deterministisch (kein RNG). Self-Tests (Flat/Ramp/Perzentil/σ-Fenster/Dedup)
laufen VOR dem Analyse-Run und müssen grün sein (sonst Exception → Exit ≠ 0).
Report: out/m3/m3_explore_b_report.json — ersetzt m3_explore_report.json (M3-1) als
Referenz-Report; das M3-1-Report bleibt als Mess-Historie.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import time as _time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DT = {"1m": 60_000, "5m": 300_000, "15m": 900_000, "30m": 1_800_000, "1h": 3_600_000,
      "4h": 14_400_000, "6h": 21_600_000, "12h": 43_200_000, "1d": 86_400_000}
N_BASE = 43
ONE_M = 60_000
H24 = 24 * 3_600_000
H72 = 72 * 3_600_000
H168 = 168 * 3_600_000
WINDOWS_1M_BARS = {"24h": 1440, "72h": 4320, "168h": 10080}   # Review-Punkt 2: Fenster explizit
SIGMA_TF_BARS = 96       # C/σ: σ = std der letzten 96 TF-Bar-Returns
PCT_WIN = 500            # C-Perzentil: letzte ~500 TF-Bars
DC_LAGS = (8, 21, 55)    # ΔC: relative Änderung über 8/21/55 Bars
APPR_KEYS = ("d5", "d20", "d50", "d100")   # d200 ≡ 0 ausgeschlossen (sonst min immer 0)
IND_KEYS = ("C_over_sigma_96", "C_pctile_500", "dC_8", "dC_21", "dC_55", "appr_min", "appr_max")
K_GRID = (1, 2, 3)
H_GRID = (("24h", 1440), ("72h", 4320), ("168h", 10080))
OFFSETS = (("moment", 0), ("t-24h", H24), ("t-48h", 48 * 3_600_000))
DEDUP_GAP = 24 * 3_600_000   # Event-Mindestabstand ≥ 24 h (Review + M3-1-Lernung)


# ---------------- Basis-Helfer ----------------

def iso(ms: int) -> str:
    return _time.strftime("%Y-%m-%dT%H:%M:%SZ", _time.gmtime(int(ms) / 1000))


def _f(x) -> float | None:
    x = float(x)
    return None if not math.isfinite(x) else x


def load_tf(tf: str) -> tuple[np.ndarray, np.ndarray, dict]:
    T = np.load(ROOT / "out" / "m2" / "tf_features" / f"{tf}_times.npy").astype(np.int64)
    F = np.load(ROOT / "out" / "m2" / "tf_features" / f"{tf}.npy").astype(np.float64)
    names = json.loads((ROOT / "out" / "m2" / "column_names.json").read_text())
    base = [b.split(".", 1)[1] for b in names[1:1 + N_BASE]]   # Block-Reihenfolge je TF
    return T, F, {b: i for i, b in enumerate(base)}


def masked_vals(mask: np.ndarray, arr: np.ndarray) -> np.ndarray:
    """arr an den mask=True-Positionen, sonst NaN (für Statistik auf Ereignismengen)."""
    return np.where(mask, arr, np.nan)


def pct(x: np.ndarray, q: float) -> float:
    return float(np.percentile(x, q))


def welch_t(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    na, nb = a.size, b.size
    va, vb = a.var(ddof=1), b.var(ddof=1)
    se = np.sqrt(va / na + vb / nb)
    if se == 0 or not (np.isfinite(va) and np.isfinite(vb)):
        return float("nan"), float("nan")
    t = (a.mean() - b.mean()) / se
    p = float(2 * (1 - 0.5 * (1 + math.erf(float(abs(t)) / math.sqrt(2)))))   # Normal-Näherung (df groß)
    return float(t), min(1.0, p)


def last_completed_1m(t1m: np.ndarray, t_mom: np.ndarray) -> np.ndarray:
    """Index der letzten 1m-Kerze, die um Moment t abgeschlossen ist (Open ≤ t−1m)."""
    return np.searchsorted(t1m, t_mom - ONE_M, side="right") - 1


def r_from(t1m: np.ndarray, c1m: np.ndarray, t_mom: np.ndarray, bars_1m: int) -> np.ndarray:
    iF = last_completed_1m(t1m, t_mom)
    ok = (iF >= 0) & (iF + bars_1m < c1m.size)
    out = np.full(t_mom.size, np.nan)
    out[ok] = c1m[iF[ok] + bars_1m] / c1m[iF[ok]] - 1.0
    return out


def tf_series(dt: int, t1m: np.ndarray, c1m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    b = (t1m // dt) * dt
    order = np.argsort(b, kind="stable")
    bs, cs = b[order], c1m[order]
    ub = np.unique(bs)
    li = np.searchsorted(bs, ub, side="right") - 1
    T, C = ub, cs[li]
    keep = (T + dt) <= (int(t1m[-1]) + ONE_M)   # nur abgeschlossene Bars
    return T[keep], C[keep]


# ---------------- Indiz-Funktionen (testbar) ----------------

def std_windows(close: np.ndarray, idx: np.ndarray, w: int, budget_mb: int = 60) -> np.ndarray:
    """std (ddof=1) der letzten w-1 Bar-Returns endend bei close[idx] (Fenster-Chunking)."""
    out = np.full(idx.size, np.nan)
    chunk = max(100, int(budget_mb * 1_000_000) // ((w + 1) * 8))
    for s in range(0, idx.size, chunk):
        i = idx[s:s + chunk]
        ok = i >= w - 1
        pos = np.clip(i[None, :] - (w - 1 - np.arange(w))[:, None], 0, close.size - 1)  # (w, chunk)
        vals = close[pos]
        r = vals[1:, :] / vals[:-1, :] - 1.0
        out[s:s + chunk] = np.where(ok, r.std(axis=0, ddof=1), np.nan)
    return out


def c_percentile_at(C: np.ndarray, idx: np.ndarray, w: int = PCT_WIN, budget_mb: int = 60) -> np.ndarray:
    """C(idx) als Anteil der letzten w C-Werte ≤ C(idx) (rolling Perzentil, chunkiert)."""
    out = np.full(idx.size, np.nan)
    chunk = max(100, int(budget_mb * 1_000_000) // ((w + 1) * 8))
    for s in range(0, idx.size, chunk):
        i = idx[s:s + chunk]
        ok = i >= w - 1
        pos = np.clip(i[None, :] - (w - 1 - np.arange(w))[:, None], 0, C.size - 1)
        win = C[pos]
        cur = C[i]
        out[s:s + chunk] = np.where(ok, (win <= cur[None, :]).mean(axis=0), np.nan)
    return out


def delta_c_at(C: np.ndarray, idx: np.ndarray, k: int) -> np.ndarray:
    """ΔC_k = C(t)/C(t−k) − 1. Flat-Konvention: C(t)=0 oder C(t−k)=0 → 0.0 (kein Rausch)."""
    i0 = idx - k
    out = np.full(idx.size, np.nan)
    avail = i0 >= 0
    flat = avail & ((C[idx] == 0) | (C[i0] == 0))
    out[flat] = 0.0
    act = avail & ~flat
    out[act] = C[idx[act]] / C[i0[act]] - 1.0
    return out


def c_over_sigma_at(C: np.ndarray, idx: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """C/σ. Flat-Konvention: σ = 0 → 0.0; σ nicht verfügbar → NaN."""
    out = np.full(idx.size, np.nan)
    ok = sigma > 0
    out[ok] = C[idx[ok]] / sigma[ok]
    zero = sigma == 0
    out[zero] = 0.0
    return out


def dedup_events(times: np.ndarray, min_gap: int) -> np.ndarray:
    """Gierig (Zeitreihenfolge): Event behalten, wenn Abstand zum letzten behaltenen ≥ min_gap."""
    order = np.argsort(times, kind="stable")
    kept: list[int] = []
    last = None
    for o in order.tolist():
        t = int(times[o])
        if last is None or t - last >= min_gap:
            kept.append(o)
            last = t
    return np.array(kept, dtype=np.int64)


def sigma_h_returns(c1m: np.ndarray, iF: np.ndarray, bars: int, n_win: int = 30, budget_mb: int = 60) -> np.ndarray:
    """σ_H(t) = std (ddof=1) der letzten n_win H-Window-Returns endend bei t.
    H-Return_i = close[iF − i·H] / close[iF − (i+1)·H] − 1  (H = bars 1m-Bars).
    Realisierte Vol des Horizonts — Maßstab für die Zielgröße (k·σ_H)."""
    n = iF.size
    out = np.full(n, np.nan)
    need = n_win * bars
    chunk = max(100, int(budget_mb * 1_000_000) // ((n_win + 1) * 8))
    for s in range(0, n, chunk):
        i = iF[s:s + chunk]
        ok = i >= need
        pos = np.clip(i[:, None] - np.arange(n_win + 1)[None, :] * bars, 0, c1m.size - 1)  # (chunk, n_win+1)
        p = c1m[pos]
        r = p[:, :-1] / p[:, 1:] - 1.0
        out[s:s + chunk] = np.where(ok, r.std(axis=1, ddof=1), np.nan)
    return out


def forward_extremes(c1m: np.ndarray, iF: np.ndarray, bars: int, budget_mb: int = 60) -> tuple[np.ndarray, np.ndarray]:
    """(max_up, min_down) = Max/Min der Closes in (t, t+bars] relativ zu close(t)."""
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


# ---------------- Self-Tests (müssen grün sein, sonst Exception → Exit ≠ 0) ----------------

def selftest() -> list[str]:
    log: list[str] = []
    n = 1200
    t = np.arange(n)

    # 1) FLAT: konstanter Kurs → C/σ = 0 (σ=0-Konvention), ΔC = 0, Perzentil definiert (=1.0), σ-Fenster = 0
    close_flat = np.full(n, 100.0)
    C_flat = np.zeros(n)
    i = t[600:]
    sigma = std_windows(close_flat, i, 96)
    assert np.all(sigma == 0.0), "FLAT: σ muss 0 sein"
    assert np.all(c_over_sigma_at(C_flat, i, sigma) == 0.0), "FLAT: C/σ muss 0 sein"
    assert np.all(delta_c_at(C_flat, i, 8) == 0.0), "FLAT: ΔC muss 0 sein"
    pc = c_percentile_at(C_flat, i, PCT_WIN)
    assert np.all(pc == 1.0), "FLAT: Perzentil muss definiert sein (=1.0 bei konstantem C)"
    assert (pc >= 0).all() and (pc <= 1).all(), "Perzentil-Skala muss in 0…1 liegen"
    log.append("flat: C/σ=0, ΔC=0, Perzentil=1.0, σ=0 ✓")

    # 2) RAMP (streng steigend C): ΔC_k = k/(i−k); Perzentil = 1.0
    C_ramp = t.astype(np.float64)
    j = 700
    for k in DC_LAGS:
        got = delta_c_at(C_ramp, np.array([j]), k)[0]
        want = C_ramp[j] / C_ramp[j - k] - 1.0
        assert abs(got - want) < 1e-12, f"RAMP: ΔC_{k} falsch"
    assert c_percentile_at(C_ramp, np.array([j]), PCT_WIN)[0] == 1.0, "RAMP: Perzentil muss 1.0 sein"
    log.append("ramp: ΔC_k exakt, Perzentil=1.0 ✓")

    # 3) FALL (streng fallend C): ΔC_k = −k/(C(i−k)); Perzentil = 1/w (nur eigener Wert ≤)
    C_fall = (n - t).astype(np.float64)
    for k in DC_LAGS:
        got = delta_c_at(C_fall, np.array([j]), k)[0]
        want = C_fall[j] / C_fall[j - k] - 1.0
        assert abs(got - want) < 1e-12, f"FALL: ΔC_{k} falsch"
    pc = c_percentile_at(C_fall, np.array([j]), PCT_WIN)[0]
    assert abs(pc - 1.0 / PCT_WIN) < 1e-12, f"FALL: Perzentil muss 1/{PCT_WIN} sein"
    log.append("fall: ΔC_k exakt, Perzentil=1/500 ✓")

    # Skala (U-3-Bug-Prävention): Perzentile sind ANTEILE in 0…1 — Schwellen-Vergleiche müssen 0.25 verwenden, NIE 25
    for C_ in (C_flat, C_ramp, C_fall):
        pcv = c_percentile_at(C_, np.array([j]), PCT_WIN)
        assert (pcv >= 0).all() and (pcv <= 1).all(), f"Perzentil-Skala verletzt (muss 0…1 sein): {pcv}"
    log.append("skala: Perzentile ∈ 0…1 (U-3-Schwelle 0.25, nicht 25) ✓")

    # 4) σ-Fenster: lineare Close → std der Returns gegen manuelle Berechnung
    close_lin = 100.0 + t.astype(np.float64)
    j2 = n - 1
    s = std_windows(close_lin, np.array([j2]), 96)[0]
    seg = close_lin[j2 - 95: j2 + 1]
    r_manual = seg[1:] / seg[:-1] - 1.0
    assert abs(s - r_manual.std(ddof=1)) < 1e-12, "σ-Fenster stimmt nicht"
    # C/σ mit explizitem σ
    assert c_over_sigma_at(np.full(10, 1.0), np.arange(10), np.full(10, 2.0))[5] == 0.5
    log.append("std_windows: exakt vs. manuell; C/σ=0.5 bei σ=2 ✓")

    # 4b) σ_H (realisierte Vol des Horizonts): konstant → 0; bekannte Returns → exakt
    s0 = sigma_h_returns(np.full(100, 50.0), np.array([99, 90]), 7, 10)
    assert np.all(s0 == 0.0), "σ_H: konstante Reihe muss 0 sein"
    c2 = np.array([100.0, 110.0, 100.0, 121.0, 100.0, 90.0])
    s2 = sigma_h_returns(c2, np.array([5]), 1, 4)[0]
    r2 = np.array([c2[5 - j] / c2[5 - j - 1] - 1.0 for j in range(4)])
    assert abs(s2 - r2.std(ddof=1)) < 1e-12, "σ_H stimmt nicht"
    log.append("sigma_h_returns: konstant=0, exakt vs. manuell ✓")

    # 5) Dedup: Mindestabstand
    times = np.array([0, 10, 20, 100, 110, 300])
    kept = dedup_events(times, 50)
    assert list(times[kept]) == [0, 100, 300], "Dedup-Fehler"
    log.append("dedup_events: [0,10,20,100,110,300] gap=50 → [0,100,300] ✓")

    # 6) Forward-Extrema: bekannte Reihe (Fenster = c[1..4] = [101, 99, 105, 97])
    c = np.array([100.0, 101.0, 99.0, 105.0, 97.0, 110.0, 108.0])
    mx, mn = forward_extremes(c, np.array([0]), 4)
    assert abs(mx[0] - (105.0 / 100.0 - 1.0)) < 1e-12, "forward max falsch"
    assert abs(mn[0] - (97.0 / 100.0 - 1.0)) < 1e-12, "forward min falsch"
    log.append("forward_extremes: exakt ✓")

    return log


# ---------------- Statistik-Helfer ----------------

def stat_block(vals: np.ndarray) -> dict | None:
    v = vals[np.isfinite(vals)]
    if v.size < 20:
        return None
    return {"n": int(v.size),
            "p25": _f(pct(v, 25)), "p50": _f(pct(v, 50)), "p75": _f(pct(v, 75)),
            "mean": _f(v.mean()), "median": _f(np.median(v))}


def below_base(vals: np.ndarray, base_p25, base_p50) -> tuple[float, float]:
    v = vals[np.isfinite(vals)]
    if v.size == 0 or base_p25 is None or base_p50 is None:
        return float("nan"), float("nan")
    return _f(float((v < base_p25).mean())), _f(float((v < base_p50).mean()))


# ---------------- Main ----------------

def main() -> None:
    t0 = _time.time()

    a = np.load(ROOT / "data" / "BTCUSDT_1m.npy")
    t1m, c1m = a[:, 0].astype(np.int64), a[:, 1].astype(np.float64)

    T1, F1, I1 = load_tf("1m")
    T5, F5, I5 = load_tf("5m")
    T15, F15, I15 = load_tf("15m")
    T1H, F1H, I1H = load_tf("1h")
    T1D, F1D, I1D = load_tf("1d")
    # TF-Row i ↔ Kerze i+off (1:1 verifiziert 2026-11-11: off=205 für 1m/5m/15m/1h, off=204 für 1d)
    TFSETS = {}
    for tf, (T, F, IX) in {"1m": (T1, F1, I1), "5m": (T5, F5, I5),
                           "15m": (T15, F15, I15), "1h": (T1H, F1H, I1H)}.items():
        cfile = np.load(ROOT / "data" / f"BTCUSDT_{tf}.npy")
        to = cfile[:, 0].astype(np.int64)
        off = int(np.searchsorted(to, T[0], side="left"))
        assert off < to.size and to[off] == T[0], f"Alignierung {tf} verletzt (off={off})"
        TFSETS[tf] = (T, F, IX, cfile[:, 1].astype(np.float64), off)

    selftest_log = selftest()

    rep: dict = {
        "phase": "M3-1b Explorative Analyse (KORRIGIERTES Design — Review 2026-11-11 eingearbeitet)",
        "generated_utc": iso(int(_time.time() * 1000)),
        "spec": "TPF-WP-002 (D-11…D-14); WH-001 v1.3 §5 M3; Nutzer-Input U-1…U-6",
        "supersedes": "out/m3/m3_explore_report.json (M3-1) — bleibt als Mess-Historie; dieser Report ist die Referenz",
        "input": {"features": "out/m2/tf_features (M2-FAZIT, Matrix-SHA 7cf5be38…; 1:1 Kerzen-Alignierung verifiziert)",
                  "candles": "data/BTCUSDT_1m.npy (M1-Manifest unverändert)"},
        "conventions": {
            "sigma_H": "σ_H(t) = std (ddof=1) der letzten 30 H-Window-Returns endend bei t — realisierte Vol des Horizonts H (H ∈ {24h:1440, 72h:4320, 168h:10080} 1m-Bars)",
            "sigma_H_lookback": {"24h": "30 Fenster ≈ 30 Tage", "72h": "30 Fenster ≈ 45 Tage",
                                 "168h": "30 Fenster ≈ 210 Tage ≈ 7 Monate (träge; erklärt abnehmende n_evaluable)"},
            "threshold": "Schwellwert(k,H) = k·σ_H(t); up: max Close in (t,t+H] / P_t − 1 ≥ thr; down: min Close in (t,t+H] / P_t − 1 ≤ −thr",
            "C_over_sigma": f"σ = std der letzten {SIGMA_TF_BARS} TF-Bar-Returns; σ=0 → 0.0 (Flat-Konvention)",
            "C_pctile": f"C(t) als Anteil der letzten {PCT_WIN} TF-Bars ≤ C(t)",
            "dC": f"ΔC_k = C(t)/C(t−k)−1, k ∈ {list(DC_LAGS)}; C=0 → 0.0 (Flat-Konvention)",
            "approach_MA200": f"min/max |d_k| über k ∈ {list(APPR_KEYS)} (d200 ≡ 0 ausgeschlossen)",
            "U3_compressed": "C-Perzentil (TF, 500 Bars) < 0.25 am Moment (unteres Quartil; Skala = Anteil 0…1)",
            "U3_break": "|Bewegung| ≥ 1·σ_72h innerhalb 72 h (k=1, H=72h, beide Richtungen)",
            "U3_recompression": "C-Perzentil (15m) bei t+72h < 0.25 UND kein Bruch",
            "event_dedup": f"Mindestabstand ≥ {DEDUP_GAP // 3_600_000} h (C′ und D′)",
            "windows_1m_bars": WINDOWS_1M_BARS,
        },
        "selftest": selftest_log,
    }

    # ================= A′ · Lead-Lag mit Autokorrelations-Kontrolle (Fix 2026-11-11) =================
    mom15 = T15 + DT["15m"]
    n15 = mom15.size
    i1g = np.searchsorted(T1, mom15 - ONE_M, side="right") - 1
    selA = np.where((i1g >= 0) & (i1g < F1.shape[0]))[0]
    A: dict = {"n_grid_moments_15m": int(n15), "n_aligned_rows": int(selA.size),
               "note": "Regime/Konsens = deskriptiv, KEIN Effekt-Claim (Review-Punkt 4). Lead-Lag mit Autokorrelations-Kontrolle (Nutzer-Gegenlesen): "
                       "'führt an' NUR gerechtfertigt, wo cross(Δ) > auto(Δ); steigende Korrelation ohne Peak = Persistenz/überlappende MA-Fenster "
                       "(15m d20 = MA20 = 5 h Fenster), kein Lead."}
    bits = (np.sign(F15[selA, I15["d5"]]) > 0) + 2 * (np.sign(F15[selA, I15["d20"]]) > 0) \
        + 4 * (np.sign(F15[selA, I15["d50"]]) > 0) + 8 * (np.sign(F15[selA, I15["d100"]]) > 0)
    counts = np.bincount(bits, minlength=16)
    A["regime_15m_d5_d20_d50_d100"] = {
        f"{'+-'[j & 1]} {'+-'[(j >> 1) & 1]} {'+-'[(j >> 2) & 1]} {'+-'[(j >> 3) & 1]}": int(c)
        for j, c in enumerate(counts) if c}
    # cross(Δ) = corr(1m d_k(t), 15m d_k(t+Δ)); auto(Δ) = corr(15m d_k(t), 15m d_k(t+Δ))
    # — beide auf demselben 15m-Gitter (gleiche Momente), damit Vergleichbarkeit gegeben ist.
    LAGS = (("Δ=0", 0), ("Δ=15m", DT["15m"]), ("Δ=30m", 2 * DT["15m"]), ("Δ=1h", DT["1h"]),
            ("Δ=2h", 2 * DT["1h"]), ("Δ=4h", DT["4h"]), ("Δ=6h", 6 * 3_600_000),
            ("Δ=8h", 8 * 3_600_000), ("Δ=12h", 12 * 3_600_000), ("Δ=24h", 24 * 3_600_000))
    i15g = np.arange(n15)   # 15m-Zeile, die um mom15[i] geschlossen ist = Gitter-Index
    lead_lag: dict = {}
    for key in ("d5", "d20"):
        row = {}
        for dlabel, delta in LAGS:
            j = np.searchsorted(T15, mom15 + delta - DT["15m"], side="right") - 1
            ok = (i1g >= 0) & (i1g < F1.shape[0]) & (j >= 0) & (j < F15.shape[0])
            cross = _f(np.corrcoef(F1[i1g[ok], I1[key]], F15[j[ok], I15[key]])[0, 1])
            auto = 1.0 if delta == 0 else _f(np.corrcoef(F15[i15g[ok], I15[key]], F15[j[ok], I15[key]])[0, 1])
            row[dlabel] = {"n": int(ok.sum()), "cross": cross, "auto": auto,
                           "excess": None if (cross is None or auto is None) else _f(cross - auto)}
        lead_lag[key] = row
    A["lead_lag_15m_grid"] = {
        "cross": "corr(1m d_k(t), 15m d_k(t+Δ))",
        "auto": "corr(15m d_k(t), 15m d_k(t+Δ)) — Kontrolle: Persistenz/überlappende MA-Fenster",
        "excess": "cross − auto; 'führt an' nur gerechtfertigt, wo excess > 0",
        "by_lag": lead_lag}
    # d20-Konsens (deskriptiv, wie M3-1)
    i5g = np.searchsorted(T5, mom15 - DT["5m"], side="right") - 1
    sel2 = np.where((i1g >= 0) & (i5g >= 0) & (i1g < F1.shape[0]) & (i5g < F5.shape[0]))[0]
    cons = ((F1[i1g[sel2], I1["d20"]] > 0).astype(int)
            + (F5[i5g[sel2], I5["d20"]] > 0).astype(int)
            + (F15[sel2, I15["d20"]] > 0).astype(int))
    r24 = r_from(t1m, c1m, mom15[sel2], 1440)   # 24 h = 1440 1m-Bars (Review-Punkt 2: korrekt benannt)
    A["consensus_d20_vs_r24h"] = {}
    for lvl in range(4):
        m_ = (cons == lvl) & ~np.isnan(r24)
        if m_.sum() < 30:
            continue
        A["consensus_d20_vs_r24h"][f"{lvl}/3 TFs mit d20>0"] = {
            "n": int(m_.sum()), "mean": _f(r24[m_].mean()), "median": _f(np.median(r24[m_]))}
    A["consensus_note"] = "deskriptiv; Medians ≈ 0 → kein Effekt (Review-Punkt 4)"
    rep["A"] = A

    # ================= B′ · Relative Verdichtung + symmetrische Ziele + U-3 =================
    TH, CH = tf_series(DT["1h"], t1m, c1m)
    mom1h = TH + DT["1h"]                       # Moment = 1h-Bar-Schluss
    nG = CH.size
    iF_grid = last_completed_1m(t1m, mom1h)
    SIG_NW = 30   # Anzahl der H-Window-Returns für σ_H (realisierte Vol des Horizonts)
    sig_H = {hname: sigma_h_returns(c1m, iF_grid, bars, SIG_NW) for hname, bars in H_GRID}

    B: dict = {
        "grid": f"1h-Gitter: {nG:,} abgeschlossene 1h-Bars aus 1m-Daten; Moment = Bar-Schluss",
        "target": (f"symmetrisch: |Bewegung innerhalb H| ≥ k·σ_H(t); σ_H = std der letzten {SIG_NW} "
                   "H-Window-Returns (realisierte Vol des Horizonts); up/down getrennt; Basisrate je (k,H) immer"),
        "n_grid": int(nG),
        "note_verdichtung": ("Befund-Einordnung (Nutzer-Gegenlesen 2026-11-11): C-Perzentil bei Ereignisstart teils ÜBER Basis "
                             "(z. B. k3/1h ≈ 0.72 vs. Basis 0.47) = Volatilitäts-Clustering (schon volatil → bewegt sich weiter), "
                             "KEIN Verdichtungs-Effekt. → U-1 'Verdichtung vor Ausbruch': keine Stütze; die über-Basis-Werte sind "
                             "der erwartete Clustering-Effekt, kein Gegenbeweis."),
    }
    # Vorwärts-Extrema je H (einmal, für alle k + U-3)
    fwd: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for hname, bars in H_GRID:
        fwd[hname] = forward_extremes(c1m, iF_grid, bars)
    # Basisraten je (k,H)
    base_rates: dict = {}
    masks: dict[str, np.ndarray] = {}
    for k in K_GRID:
        for hname, bars in H_GRID:
            mx, mn = fwd[hname]
            sig = sig_H[hname]
            ev_ok = ~np.isnan(sig) & (iF_grid >= 0)
            thr = k * sig
            up = ev_ok & (mx >= thr)
            down = ev_ok & (mn <= -thr)
            base_rates[f"k{k}_{hname}"] = {
                "threshold": f"k={k}, H={hname} = {bars} 1m-Bars; thr = {k}·σ_H(t)",
                "n_evaluable": int(ev_ok.sum()),
                "share_up": _f(up.sum() / ev_ok.sum()), "share_down": _f(down.sum() / ev_ok.sum()),
                "share_both": _f((up & down).sum() / ev_ok.sum()),
                "median_max_up_all": _f(np.median(mx[ev_ok])), "median_min_down_all": _f(np.median(mn[ev_ok])),
            }
            for d in ("up", "down"):
                masks[f"k{k}_{hname}_{d}"] = (up if d == "up" else down)
    B["base_rates"] = base_rates

    # Indikatoren je TF × Offset am Gitter (Basis) + Statistik in Ereignismengen
    def ind_at(tf: str, t_mom: np.ndarray) -> dict[str, np.ndarray]:
        T, F, IX, close_tf, off = TFSETS[tf]
        C = F[:, IX["C"]]
        n = t_mom.size
        idx = np.searchsorted(T, t_mom - DT[tf], side="right") - 1
        ok = (idx >= 0) & (idx < F.shape[0])
        i = idx[ok]
        res: dict[str, np.ndarray] = {}
        for name in IND_KEYS:
            arr = np.full(n, np.nan)
            if i.size:
                if name == "C_over_sigma_96":
                    sig = std_windows(close_tf, i + off, SIGMA_TF_BARS)
                    arr[ok] = c_over_sigma_at(C, i, sig)
                elif name == "C_pctile_500":
                    arr[ok] = c_percentile_at(C, i, PCT_WIN)
                elif name[:2] == "dC":
                    arr[ok] = delta_c_at(C, i, int(name[3:]))
                else:
                    M = np.abs(np.column_stack([F[i, IX[k]] for k in APPR_KEYS]))
                    arr[ok] = M.min(axis=1) if name == "appr_min" else M.max(axis=1)
            res[name] = arr
        return res

    ind: dict[str, dict[str, dict[str, np.ndarray]]] = {
        tf: {offname: ind_at(tf, mom1h - oms) for offname, oms in OFFSETS}
        for tf in TFSETS}

    def base_stats_of(tf: str, offname: str) -> dict:
        out = {}
        for name in IND_KEYS:
            s = stat_block(ind[tf][offname][name])
            if s:
                out[name] = {kk: s[kk] for kk in ("n", "p25", "p50", "p75")}
        return out

    B["indicators_base"] = {tf: {off: base_stats_of(tf, off) for off, _ in OFFSETS} for tf in TFSETS}

    events_out: dict = {}
    for key, m_ in masks.items():
        row = {}
        for tf in TFSETS:
            trow = {}
            for off, _ in OFFSETS:
                bs = base_stats_of(tf, off)
                orow = {}
                for name in IND_KEYS:
                    vals = masked_vals(m_, ind[tf][off][name])
                    st = stat_block(vals)
                    if st is None:
                        continue
                    b = bs.get(name, {})
                    bp25, bp50 = b.get("p25"), b.get("p50")
                    lo25, lo50 = below_base(vals, bp25, bp50)
                    orow[name] = {"n": st["n"], "p25": st["p25"], "p50": st["p50"], "p75": st["p75"],
                                  "base_p25": bp25, "base_p50": bp50,
                                  "below_base_p25": lo25, "below_base_p50": lo50}
                trow[off] = orow
            row[tf] = trow
        events_out[key] = {"n_events": int(m_.sum()), "by_tf_offset": row}
    B["events"] = events_out

    # U-3 · Verdichtet → Bruch vs. Re-Kompression (Übergangs-Verteilung)
    p15_0 = ind["15m"]["moment"]["C_pctile_500"]
    p1h_0 = ind["1h"]["moment"]["C_pctile_500"]
    mx72, mn72 = fwd["72h"]
    sig72 = sig_H["72h"]
    break72 = (~np.isnan(sig72) & (iF_grid >= 0)) & ((mx72 >= sig72) | (mn72 <= -sig72))
    p15_72 = ind_at("15m", mom1h + H72)["C_pctile_500"]
    recomp = (~break72) & (p15_72 < 0.25) & np.isfinite(p15_72)   # SKALA: Anteil 0…1 (Fix 2026-11-11)
    u3 = {}
    for tf, p0 in (("15m", p15_0), ("1h", p1h_0)):
        comp = (p0 < 0.25) & np.isfinite(p0)   # SKALA: Perzentil = Anteil 0…1 (Fix 2026-11-11: war "< 25" = alles)
        nb, nr, no = int((comp & break72).sum()), int((comp & recomp).sum()), int((comp & ~(break72 | recomp)).sum())
        u3[tf] = {"n_compressed": int(comp.sum()),
                  "n_break_72h": nb, "n_recompression": nr, "n_other": no,
                  "share_break": _f(nb / comp.sum()) if comp.sum() else None,
                  "share_recompression": _f(nr / comp.sum()) if comp.sum() else None,
                  "share_other": _f(no / comp.sum()) if comp.sum() else None}
    B["U3_compression_transition"] = {
        "definition": "verdichtet = C-Perzentil (TF, 500 Bars) < 0.25 am Moment (unteres Quartil; Perzentil-Skala = Anteil 0…1); Bruch = |Bewegung| ≥ 1·σ_72h in 72 h (k=1, H=72h, beide Richtungen); Re-Kompression = C-Perzentil (15m) bei t+72h < 0.25 UND kein Bruch",
        "by_tf": u3}
    rep["B"] = B

    # ================= C′ · 50/100-Nachziehen — korrektes Design =================
    C_res: dict = {}
    NWIN = {"15m": 24, "1h": 12, "1d": 5}     # 6 h / 12 h / 5 d je TF (N Bars)
    for tf, (T, F, IX) in {"15m": (T15, F15, I15), "1h": (T1H, F1H, I1H), "1d": (T1D, F1D, I1D)}.items():
        d20, d50, d100 = F[:, IX["d20"]], F[:, IX["d50"]], F[:, IX["d100"]]
        n = F.shape[0]
        Nw = NWIN[tf]
        cross = (d20 > 0) & (np.roll(d20, 1) <= 0)
        cross[0] = False
        ev = np.where(cross & (np.arange(n) + Nw < n))[0]
        # t* = t + N (Entscheidungspunkt); Gruppenbildung NUR mit Info bis t*
        tstar = T[ev] + (Nw + 1) * DT[tf]
        d20win = np.lib.stride_tricks.sliding_window_view(d20, Nw + 1)[ev]
        failure = d20win[:, 1:].min(axis=1) <= 0
        follow = (~failure) & (d50[ev + Nw] > 0) & (d100[ev + Nw] > 0)
        mixed = ~(failure | follow)
        # Outcome: Return ab t* auf t*+72h (4320 1m-Bars) — keine Überlappung mit Selektionsfenster
        r = r_from(t1m, c1m, tstar, 4320)
        base = r[~np.isnan(r)]
        base_rate = {"n": int(base.size), "mean": _f(base.mean()), "median": _f(np.median(base)),
                     "share_gt0": _f((base > 0).mean())} if base.size else None
        # Dedup ≥ 24 h (unabhängige Events)
        keep = dedup_events(T[ev] + DT[tf], DEDUP_GAP)
        grp = {"follow": follow, "failure": failure, "mixed": mixed}
        groups = {}
        for name in ("follow", "failure", "mixed"):
            mm = grp[name][keep] & ~np.isnan(r[keep])
            if mm.sum() >= 2:
                groups[name] = {"n": int(mm.sum()), "mean": _f(r[keep][mm].mean()),
                                "median": _f(np.median(r[keep][mm])),
                                "share_gt0": _f((r[keep][mm] > 0).mean()),
                                "median_minus_base_median": _f(np.median(r[keep][mm]) - np.median(base))}
            else:
                groups[name] = {"n": int(mm.sum())}
        welch = {}
        for a_name, b_name in (("follow", "failure"), ("follow", "mixed"), ("failure", "mixed")):
            va = r[keep][grp[a_name][keep] & ~np.isnan(r[keep])]
            vb = r[keep][grp[b_name][keep] & ~np.isnan(r[keep])]
            if va.size >= 20 and vb.size >= 20:
                tstat, pval = welch_t(va, vb)
                welch[f"{a_name}_minus_{b_name}"] = {"t": _f(tstat), "p": _f(pval), "n_a": int(va.size), "n_b": int(vb.size)}
        C_res[tf] = {
            "event": "d20-Kreuzung ↑; t* = t + N", "N_bars": f"{Nw} ({'6h' if tf=='15m' else '12h' if tf=='1h' else '5d'})",
            "groups_rule": "failure = min d20 (t, t*] ≤ 0; follow = d50(t*)>0 ∧ d100(t*)>0; sonst mixed — NUR Info bis t*",
            "outcome": "Return t* → t*+72h (4320 1m-Bars)",
            "events_all": int(ev.size), "dedup_kept": int(keep.size),
            "base_rate_all_events": base_rate,
            "groups_dedup": groups, "welch_dedup": welch,
        }
    # Mehrfachtest-Kontrolle (Nutzer-Gegenlesen 2026-11-11): 3 TF × 3 Paare = 9 Welch-Tests
    pvals = [v["p"] for c in C_res.values() for v in c.get("welch_dedup", {}).values()
             if v.get("p") is not None]
    bonf = 0.05 / 9
    C_res["verdict"] = {
        "n_welch_tests": len(pvals),
        "bonferroni_threshold": round(bonf, 6),
        "min_p": min(pvals) if pvals else None,
        "significant_after_bonferroni": bool(pvals and min(pvals) < bonf),
        "note": "15m follow−failure p≈0.04 über der Bonferroni-Schwelle (~0.0056); 1h gegenläufig (failure > follow) → "
                "kein konsistentes Signal. '50/100-Nachziehen' = NICHT bestätigt (Richtung 15m = Hinweis, kein Befund; "
                "konsistent mit I-7: MA-Zustand allein ≠ Edge).",
    }
    rep["C"] = C_res

    # ================= D′ · k-NN-Erstprobe mit Basisrate =================
    mu, sd = F15.mean(axis=0), F15.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (F15 - mu) / sd
    t_last = int(T15[-1])
    mom15_last = T15 + DT["15m"]
    # Basisraten über ALLE gültigen 15m-Zeilen (Fenster korrekt benannt)
    base_all: dict = {}
    for label, bars in (("r24h", 1440), ("r72h", 4320), ("r7d", 10080)):
        r = r_from(t1m, c1m, mom15_last, bars)
        v = r[~np.isnan(r)]
        if v.size:
            base_all[label] = {"n": int(v.size), "share_gt0": _f((v > 0).mean()),
                               "median": _f(np.median(v)), "mean": _f(v.mean())}
    cand = (np.abs(T15 - t_last) >= DEDUP_GAP)
    cand[-(72 * 60 // 15) - 1:] = False                       # ohne 72-h-Outcome-Fenster (aktuelles Ende)
    cidx = np.where(cand)[0]
    dist = np.sqrt(((Z[cidx] - Z[-1]) ** 2).sum(axis=1))
    order = np.argsort(dist)
    chosen: list[int] = []
    for o in order:
        if len(chosen) >= 10:
            break
        if all(abs(int(T15[cidx[o]]) - int(T15[cidx[c]])) >= DEDUP_GAP for c in chosen):
            chosen.append(o)
    top = cidx[np.array(chosen)]
    order = np.array(chosen)
    D_res: dict = {
        "current_state": {"time": iso(t_last), "C15m": float(F15[-1, I15["C"]]),
                          "d20_15m": float(F15[-1, I15["d20"]])},
        "base_rate_all_15m_rows": base_all,
        "top10": [
            {"time": iso(int(T15[j])), "dist": float(dist[order[k]]),
             "r24h": _f(r_from(t1m, c1m, T15[top] + DT["15m"], 1440)[k]),
             "r72h": _f(r_from(t1m, c1m, T15[top] + DT["15m"], 4320)[k]),
             "r7d": _f(r_from(t1m, c1m, T15[top] + DT["15m"], 10080)[k])}
            for k, j in enumerate(top)],
        "note": "43-d 15m-Raum (z-normiert), Kandidaten ≥ 24 h voneinander entfernt; Top-10 NUR gegen Basisrate werten (Review-Punkt 5). Fenster: r24h=1440, r72h=4320, r7d=10080 1m-Bars. M4 = k-NN im vollen S_total-Raum (387 d).",
    }
    rep["D"] = D_res

    # ---------------- Report + Determinismus ----------------
    rep["selftest"] = selftest_log
    _core = {k: v for k, v in rep.items() if k not in ("generated_utc", "elapsed_s")}
    rep["content_sha256"] = hashlib.sha256(
        json.dumps(_core, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
    rep["elapsed_s"] = round(_time.time() - t0, 1)

    out = ROOT / "out" / "m3"
    out.mkdir(exist_ok=True)
    rpt = out / "m3_explore_b_report.json"
    rpt.write_text(json.dumps(rep, indent=2, ensure_ascii=False))

    # ---------------- Konsole: kompakte Zusammenfassung ----------------
    print(f"M3-1b Explorative Analyse ({rep['elapsed_s']} s) — Self-Tests: {'; '.join(selftest_log)}")
    for key in ("d5", "d20"):
        row = A["lead_lag_15m_grid"]["by_lag"][key]
        parts = []
        for l, v in row.items():
            if v["cross"] is None:
                continue
            excess = "–" if v["excess"] is None else f"excess={v['excess']:+.3f}"
            parts.append(f"{l}: cross={v['cross']:.3f}/auto={v['auto']:.3f} {excess}")
        print(f"A′ · {key} (cross = corr(1m d_k(t), 15m d_k(t+Δ)); auto = 15m-Kontrolle; 'führt an' nur wo excess > 0):")
        print("    " + "  ".join(parts))
    print(f"A′ · d20-Konsens vs. r24h (deskriptiv): "
          f"{[(k, v['median']) for k, v in A['consensus_d20_vs_r24h'].items()]}")
    print("B′ · Basisraten (Anteil up / down je k,H):")
    for kname in ("k1_24h", "k2_24h", "k3_24h", "k1_72h", "k2_72h", "k3_72h", "k1_168h", "k2_168h", "k3_168h"):
        b = base_rates[kname]
        print(f"    {kname:>9}: up={b['share_up']:.4f} down={b['share_down']:.4f} n={b['n_evaluable']:,}")
    print("B′ · U-3 (verdichtet → Bruch vs. Re-Kompression):")
    for tf, u in u3.items():
        print(f"    {tf}: n={u['n_compressed']:,} break={u['share_break']} recomp={u['share_recompression']} other={u['share_other']}")
    print("C′ · 50/100-Nachziehen (korrigiert: Gruppe bei t*, Outcome ab t*):")
    for tf in ("15m", "1h", "1d"):
        c = C_res[tf]
        g = c["groups_dedup"]
        br = c["base_rate_all_events"]
        print(f"    {tf}: events={c['events_all']:,} (dedup {c['dedup_kept']:,}); "
              f"Basis Med={br['median'] if br else None} gt0={br['share_gt0'] if br else None}; "
              f"follow Med={g['follow'].get('median')} (n={g['follow']['n']}), "
              f"failure Med={g['failure'].get('median')} (n={g['failure']['n']}), "
              f"mixed Med={g['mixed'].get('median')} (n={g['mixed']['n']}); "
              f"Welch f−f: {c['welch_dedup'].get('follow_minus_failure', {})}")
    v_ = C_res["verdict"]
    print(f"C′ · Mehrfachtest: {v_['n_welch_tests']} Welch-Tests, Bonferroni-Schwelle {v_['bonferroni_threshold']}, "
          f"min_p={v_['min_p']}, signifikant nach Korrektur: {v_['significant_after_bonferroni']}")
    print(f"D′ · Basisraten 15m: {base_all}")
    print(f"D′ · Top-10 r72h: {[t['r72h'] for t in D_res['top10']]}")
    print(f"D′ · Top-10 r7d:  {[t['r7d'] for t in D_res['top10']]}")
    print(f"Report: {rpt} (content_sha256 {rep['content_sha256'][:16]}…)")


if __name__ == "__main__":
    main()
    sys.exit(0)
