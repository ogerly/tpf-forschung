#!/usr/bin/env python
"""Kaskade Phase A0 + A — Beschreibung + Dual-Null (TPF-WP-006, D-37/D-39).

Phase A0 · Rückblick an Wendepunkten (Nutzer-Sicht) + t-messbare Kontrollgruppe (WP-006 §5-A0)
Phase A  · Kreuzungs-Ereignisse + Kaskaden-Kennzahlen ALS ZAHLEN + Dual-Null (D-37)
           + Power-Check der 1d-Null (100d/200d-Blöcke)
           + HAUPT-Stichprobe = Episoden (D-R3-1: gleiche Richtung <=1h = 1 Start, real UND Null identisch)
           (τ-Gruppen-Korrelation entfernt, D-R3-2 / Nutzer-Review 2026-11-13: 4 Invaliditäten)

Konventionen (Fixes Claude-Review 2026-11-12; siehe TPF-WP-006 file_protocol):
- Zeitstempel = Kerzen-Open + dt (Wissenszeitpunkt; kausal, kein Look-Ahead) —
  zuvor überall Bar-Open; Matching auf t−dt (letzte ABGESCHLOSSENE Kerze, M2-Konvention).
- Real und Null = GLEICHER Konstruktionsweg: resample_completed + rückwärts sma
  (M2-identisch), NaN-bewusste Sign-Flips, Δ = (MA_a − MA_b)/MA200 × 100.
  (P1: Längen-Krash behoben; P2: Null enthält die mechanische Fortpflanzung.)
- depth = GRÖBSTES bestätigtes Intervall (P3-Fix; zuvor feinstes).
- Embargo: Ereignisse mit T + 72h > SEL_END fallen aus den Kaskaden-Statistiken
  (komplett 72h-Fenster innerhalb Selektion; OOS 2025/26 unangetastet, D-21).
- Bootstrap/GARCH-Pfade auf In-Sample-Historie (Datenstart 2017-08 → 2024-12; 2017er =
  Warmup-Vorlauf, symmetrisch zur realen M2-Datei; OOS 2025/26 unangetastet).
- Outcome (≥1σ_72h) gemessen NACH der letzten Bestätigung (Hindsight-Fix);
  from_T = Diagnose (alte Definition).
- A0: TP-Seite UND Kontrollseite = identische 24h-Fenster-Statistik endend am
  Zeitstempel (P7: Äpfel mit Äpfeln); Wendepunkt = Extrem-Index (P6);
  Kandidaten sortiert → Ausschlusszone wirkt (P5); Fenster = 24 h (P4).
- Pflicht-Test: Pipeline-Konsistenz — Null-Konstruktion auf dem ECHTEN Kurs
  muss die realen Ereignisse (M2-Produkt) reproduzieren (Report-Sektion).
- HAUPT-Stichprobe (D-R3-1): Episoden — gleiche Richtung, aufeinanderfolgende Ereignisse
  <=1h = 1 Kaskadenstart; Repräsentant = erstes Ereignis. Dieselbe Regel läuft im Null
  (null_kaskade + Bootstrap + GARCH) identisch. Roh-Events = nur für den Real-vs-Null-Vergleich.
- τ-Gruppen-Korrelation: ENTFERNT (D-R3-2, Nutzer-Review 2026-11-13; Redundanz bereits
  arithmetisch belegt: 24/63 Zellen gleiche Fensterlänge).

Disziplin:
- NUR Selektionsperiode 2018-03-01 → 2024-12-31 (D-21; OOS 2025/26 unangetastet)
- Keine Modelle, kein OOS, keine neuen Kandidaten nach Ergebnis-Ansicht
- Start-Familie vorab fixiert (D-39): Paare (2-20, 5-20, 9-50), Trigger 1m/5m,
  Bestätigungsfenster 72 h, Whipsaw-Fenster 6 h, Zigzag-Schwelle 3×Bar-Std (Sensitivität 2×)
- Null (D-37): Block-Bootstrap (L = 2 d = 2.880 1m-Bars; zuverlässig bis ~6h-Skala)
  + GARCH(1,1)-Pfade (Vol-Clustering, Klasse registriert; trägt 12h/1d);
  beide berichtet, Spreizung = Null-Sensitivität
- Power-Check: 1d-Statistik bei L ∈ {100 d, 200 d} (+ Haupt-Null-Punkt L = 2 d aus Bootstrap)
- Deterministisch: Seed 42, OMP/OPENBLAS_NUM_THREADS=1, content_sha256 ohne Zeitstempel

Aufruf:
  KASKADE_MODE=selftests  → nur Self-Tests (Schnell)
  KASKADE_MODE=quick      → Pipeline-Smoke (5 Bootstrap- + 5 GARCH-Pfade + Pipeline-Konsistenz)
  KASKADE_MODE=full       → vollständig (500 + 200 + Power-Check 2×100)  [Default]
  KASKADE_MODE=a0only     → nur A0 (Defekt-Iteration D-R3-4, ≈2 min; eigener Report: _a0only.json)

Report: out/kaskade/kaskade_a0a_report.json (a0only: kaskade_a0a_report_a0only.json)
"""
import json
import os
import sys
import time
import hashlib
import datetime

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np

# Gleiche MA-Konstruktion wie das verifizierte M2-Produkt (rückwärts-SMA auf TF-Closes,
# resample_completed = identisch M1-Synthese). Null + real = derselbe Codepfad.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m2_features import resample_completed, sma, DT_MS as M2_DT_MS  # noqa: E402

# ---------------------------------------------------------------- Konstanten
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, "data")
M2 = os.path.join(ROOT, "out", "m2")
OUT = os.path.join(ROOT, "out", "kaskade")

SEED = 42
SEL_START = 1_520_153_600_000  # 2018-03-01 00:00 UTC (ms)
SEL_END = 1_735_689_600_000    # 2025-01-01 00:00 UTC (ms) — exklusive
ONE_M_MS = 60_000

TF_BARS = {"1m": 1, "5m": 5, "15m": 15, "30m": 30, "1h": 60,
           "4h": 240, "6h": 360, "12h": 720, "1d": 1440}
PAIRS = [(2, 20), (5, 20), (9, 50)]          # D-39 (vorab fixiert)
TRIG_TFS = ["1m", "5m"]                      # D-39
CONF_TFS = ["15m", "30m", "1h", "4h", "6h", "12h", "1d"]
W_CONF_H = 72                                # Bestätigungsfenster (registriert)
W_CONF_MS = W_CONF_H * 3_600_000
SEL_END_EV = SEL_END - W_CONF_MS             # Embargo: komplettes 72h-Fenster in Selektion
W_WHIP_H = 6                                 # Whipsaw-Fenster (registriert)
W_DEDUP_MS = 3_600_000                       # Dedup-Diagnose: gleiche Richtung ≤1h = 1 Start (deskriptiv)
ZIGZAG_K = 3                                 # A0-Wendepunkte (registriert)
ZIGZAG_K_SENS = 2                            # Sensitivität
A0_W_H = 24                                  # A0-Fenster vor Wendepunkt (h)
A0_W_MS = A0_W_H * 3_600_000                 # P4-Fix: 24 h in ms (zuvor A0_W_H*60000 = 24 MIN)
A0_W_BARS = A0_W_H * 60                      # 1440 1m-Bars
A0_TF_TARGETS = ["5m", "15m", "1h", "1d"]    # Zoomstufen
N_CONTROL = 200_000
EXCL_H = 12                                  # Kontroll-Ausschlusszone um TPs (h)
MIN_CTRL = 1_000
N_BOOT_FULL, N_BOOT_QUICK = 500, 5
BOOT_BLOCK = 2 * 1440                        # 2 d = 2.880 1m-Bars (D-37a: zuverlässig bis ~6h-Skala;
                                             # 12h ≈ 34 Blöcke, 1d ≈ 17 Blöcke → schwach, dafür GARCH-Null D-37b)
N_GARCH_FULL, N_GARCH_QUICK = 200, 5
GARCH_FIT_N = 100_000                        # Fit-Subsample (aufeinanderfolgend, Selektionsmitte)
# F-R4b-1 (Runde 4b): 2-d-Punkt IN DERSELBEN Funktion (gleiche Definition wie Real, ≥1 Paar) —
# vorher war L=2d nur der getrennte null_bootstrap-Punkt und L=100d/200d eine ANDERE Definition
# (Mittel der Paare je Ereignis) → nicht vergleichbar. Jetzt variiert NUR die Blocklänge.
POWER_BLOCKS = [2 * 1440, 100 * 1440, 200 * 1440]      # 2 d / 100 d / 200 d
POWER_N_FULL = 100
H_72B = 4320                                 # 72 h in 1m-BARS (72 h = 4320 min)
R72_LOOKBACK = 30                            # σ_72h: letzte 30 72h-Returns (D-16)
SIG_LOOKBACK_BARS = R72_LOOKBACK * H_72B     # 129.600 1m-Bars

MODE = os.environ.get("KASKADE_MODE", "full")
N_BOOT = N_BOOT_QUICK if MODE == "quick" else N_BOOT_FULL
N_GARCH = N_GARCH_QUICK if MODE == "quick" else (0 if MODE in ("selftests", "a0only") else N_GARCH_FULL)
POWER_N = POWER_N_FULL if MODE == "full" else (5 if MODE == "quick" else 0)

SELFTESTS = []
def st(name, cond, detail=""):
    SELFTESTS.append({"name": name, "ok": bool(cond), "detail": detail})
    if not cond:
        print(f"SELFTEST FEHLGESCHLAGEN: {name} {detail}", flush=True)

# ---------------------------------------------------------------- Basis-Helfer
def sign_flips(d):
    """Vorzeichenwechsel von d; NaN = unbestimmt (kein Zustand) — Wertewechsel an
    der NaN-Grenze zählt NICHT (P2-Konsistenz: reale M2-Dateien sind geschnitten,
    synthetische Δ-Serien haben NaN-Warmup).
    Returns (ch, dirn): ch = Index, an dem d sein Vorzeichen ändert (beidseitig gültig);
    dirn +1 = von ≤0 auf >0, −1 = von >0 auf ≤0."""
    valid = ~np.isnan(d)
    s = (d > 0).astype(np.int8)
    ch = np.where(valid[1:] & valid[:-1] & (s[1:] != s[:-1]))[0] + 1
    dirn = np.where(s[ch] > s[ch - 1], 1, -1).astype(np.int8)
    return ch, dirn

def zigzag(c, frac):
    """Zigzag mit relativer Schwelle. Returns (tp_idx, tp_dir):
    tp_idx = Index des EXTREMS (nicht der Bestätigungsbar — P6-Fix);
    tp_dir +1 = Hoch (Rallye endete), −1 = Tief."""
    tp_i, tp_d = [], []
    extreme = c[0]; extreme_i = 0; direction = 0
    for i in range(1, len(c)):
        p = c[i]
        rel = (p - extreme) / extreme
        if direction == 0:
            if rel >= frac:
                direction = 1; extreme = p; extreme_i = i
            elif rel <= -frac:
                direction = -1; extreme = p; extreme_i = i
        elif direction == 1:
            if p > extreme:
                extreme = p; extreme_i = i
            elif (extreme - p) / extreme >= frac:
                tp_i.append(extreme_i); tp_d.append(+1); direction = -1; extreme = p; extreme_i = i
        else:
            if p < extreme:
                extreme = p; extreme_i = i
            elif (p - extreme) / extreme >= frac:
                tp_i.append(extreme_i); tp_d.append(-1); direction = 1; extreme = p; extreme_i = i
    return np.array(tp_i, dtype=np.int64), np.array(tp_d, dtype=np.int8)

def depth_from_has(has):
    """depth = GRÖBSTES bestätigtes Intervall: CONF_TFS-Index j → j+1; 0 = keine (P3-Fix)."""
    n_conf = has.shape[1]
    depth = np.zeros(has.shape[0], dtype=np.int32)
    for j in range(n_conf):
        depth = np.where(has[:, j], j + 1, depth)
    return depth

def episode_starts(T, dirn, w_ms):
    """Episoden-Start-Indizes (D-R3-1, BESTEHENDE Regel — nicht neu zugeschnitten).
    Kausale Formulierung (Nutzer-Runde 3): ein Ereignis ist ein Start, wenn in der Stunde
    davor (Lücke > w_ms) kein Ereignis gleicher Richtung lag — reine Vergangenheitsprüfung,
    KEINE Zukunft. T muss zeitlich aufsteigend sortiert sein. Returns Indizes des ERSTEN
    Ereignisses je Lauf (in T) — der Repräsentant der Episode („1 Start“).
    AUFFAELLIGKEIT (Doku, Runde 3): Auf 1m kreuzen 3 Paare so dicht, dass Ketten fast nie
    abreißen (673.286 roh → 5.412 Episoden). Die 1m-Episoden sind faktisch Starts nach
    >= 1 ruhiger Stunde = Ausbrüche aus ruhigen Phasen — eine ANDERE Population als
    „alle Ereignisse“. Real-vs-Null bleibt gültig (Null zählt identisch), die
    Interpretation der 1m-Episoden-Statistik ändert sich."""
    starts = []
    for d_ in (1, -1):
        idx = np.where(dirn == d_)[0]
        if len(idx) == 0:
            continue
        t = T[idx]
        is_start = np.empty(len(idx), dtype=bool)
        is_start[0] = True
        is_start[1:] = np.diff(t) > w_ms
        starts.extend(int(i) for i in idx[is_start])
    return np.array(sorted(starts), dtype=np.int64)

def pct_rank(values, x):
    """Anteil von values <= x (0..1)."""
    sv = np.sort(values)
    return np.searchsorted(sv, x, side="right") / len(sv)

def window_maxmin_at(price, idx, H, chunk=20_000):
    """Für jede Index i in idx: max/min von price[i+1 .. i+H] (chunked Take)."""
    n = len(price)
    idx = np.clip(idx, 0, max(0, n - 1 - H)).astype(np.int64)
    mx = np.empty(len(idx)); mn = np.empty(len(idx))
    offs = np.arange(H, dtype=np.int64)
    for s in range(0, len(idx), chunk):
        e = min(s + chunk, len(idx))
        base = idx[s:e, None] + 1 + offs[None, :]
        base = np.clip(base, 0, n - 1)
        vals = price[base]
        mx[s:e] = vals.max(axis=1); mn[s:e] = vals.min(axis=1)
    return mx, mn

def last_close_idx(times1m, t_ms):
    """Index der letzten 1m-Kerze, die um t_ms ABGESCHLOSSEN ist (M2-Konvention t−dt; kausal)."""
    return np.clip(np.searchsorted(times1m, t_ms - ONE_M_MS, side="right") - 1,
                   0, len(times1m) - 1)

def window_mean_at(cs, idx, w):
    """Fenster-Mittel: cs = Prefixsumme (len n+1, cs[0]=0); out[i] = mean(x[idx[i]−w+1 .. idx[i]])."""
    i1 = np.clip(idx, w - 1, len(cs) - 1)
    return (cs[i1 + 1] - cs[i1 + 1 - w]) / w

def count_crossings_window(cum, tt, t_end, w_ms):
    """Kreuzungszahl im Fenster [t_end−w_ms, t_end] je t_end (vektoriert; cum = cumsum-Marken, tt = Kreuzungs-Zeitgitter)."""
    j0 = np.searchsorted(tt, t_end - w_ms, side="left")
    j1 = np.searchsorted(tt, t_end, side="right")
    out = np.zeros(len(t_end), dtype=np.int64)
    m = j1 > j0
    if not m.any():
        return out
    out[m] = cum[np.clip(j1 - 1, 0, len(cum) - 1)[m]]
    sub = m & (j0 - 1 >= 0)
    out[sub] -= cum[(j0 - 1)[sub]]
    return out

def exclude_near(tp_times, cand_times, d_ms):
    """Kandidaten innerhalb ±d_ms eines TP entfernen (TP- und Kandidaten-Zeiten sortiert aufsteigend —
    P5: searchsorted setzt sortierte Daten voraus). Returns (survivors_mask, n_violations):
    n_violations = Überlebende innerhalb ±d_ms (0 = Zone wirksam)."""
    near = np.zeros(len(cand_times), dtype=bool)
    for t in tp_times:
        i0 = int(np.searchsorted(cand_times, int(t) - d_ms, side="left"))
        i1 = int(np.searchsorted(cand_times, int(t) + d_ms, side="right"))
        if i1 > i0:
            near[i0:i1] = True
    surv = ~near
    viol = 0
    if len(tp_times):
        for t in tp_times:
            i0 = int(np.searchsorted(cand_times, int(t) - d_ms, side="left"))
            i1 = int(np.searchsorted(cand_times, int(t) + d_ms, side="right"))
            viol += int(np.sum(surv[i0:i1]))
    return surv, viol

def iso_years(t_ms):
    """Exakte UTC-Kalenderjahre (Jahresgrenzen) — ersetzt die 48..54-Epoche-Schlüssel."""
    starts = np.array([int(datetime.datetime(int(y), 1, 1, tzinfo=datetime.timezone.utc).timestamp() * 1000)
                       for y in range(2017, 2028)])
    years = np.arange(2017, 2028)
    return years[np.clip(np.searchsorted(starts, t_ms, side="right") - 1, 0, len(years) - 1)]

def fit_garch11(r, max_iter=200):
    """GARCH(1,1): σ²_t = ω + α·r²_{t-1} + β·σ²_{t-1}, Normal-LogLikelihood, L-BFGS-B."""
    from scipy.optimize import minimize
    r2 = r * r
    var0 = float(np.var(r))
    def ll(theta):
        w, a, b = theta
        if w <= 1e-12 or a < 0 or b < 0 or a + b >= 0.999999:
            return -1e18
        n = len(r)
        h = np.empty(n); h[0] = var0
        for t in range(1, n):
            h[t] = w + a * r2[t - 1] + b * h[t - 1]
        if (h <= 0).any():
            return -1e18
        return -0.5 * float(np.sum(np.log(h) + r2 / h))
    best = None
    for a0, b0 in [(0.05, 0.90), (0.10, 0.85), (0.20, 0.75)]:
        w0 = max(var0 * (1 - a0 - b0), 1e-12)
        res = minimize(lambda th: -ll(th), [w0, a0, b0], method="L-BFGS-B",
                       bounds=[(1e-12, None), (0.0, 0.999), (0.0, 0.999)],
                       options={"maxiter": max_iter, "ftol": 1e-10})
        val = -res.fun
        if best is None or val > best[0]:
            best = (val, res.x)
    w, a, b = best[1]
    return float(w), float(a), float(b)

def sim_garch11(n, w, a, b, rng):
    """GARCH(1,1)-Simulation (rekursiv; registrierte Vol-Klasse)."""
    r = np.empty(n)
    h = w / max(1e-9, 1 - a - b)
    r2 = 0.0
    for t in range(n):
        z = rng.standard_normal()
        r[t] = np.sqrt(max(h, 1e-12)) * z
        h = w + a * r2 + b * h
        r2 = r[t] * r[t]
    return r

# ---------------------------------------------------------------- M2-identischer Pfad (Real + Null)
def build_ma_cache(times1m, price, tfs):
    """TF-Gitter (resample_completed = abgeschlossene Kerzen, kalendergerecht) je tf.
    MA-Serien (rückwärts sma) füllt delta_series lazy (cache["ma"])."""
    cache = {"grid": {}, "ma": {}}
    for tf in tfs:
        T, C = resample_completed(times1m, price, M2_DT_MS[tf])
        cache["grid"][tf] = (T, C)
    return cache

def delta_series(cache, tf, pair):
    """Δ = (MA_a − MA_b)/MA200 × 100 — EXAKTE M2-Δ-Definition (gleiche Gültigkeitsregion:
    NaN bis MA200 definiert ist). Returns (delta, t_close); t_close[i] = Kerzen-Open + dt
    (Wissenszeitpunkt — die Kreuzung ist erst dann bekannt)."""
    T, C = cache["grid"][tf]
    for k in (pair[0], pair[1], 200):
        key = (tf, k)
        if key not in cache["ma"]:
            cache["ma"][key] = sma(C, k)
    # MA-Warmup-Region ist NaN (bis MA200 definiert) → NaN/NaN = "invalid value"-Warning;
    # korrekt ignoriert (NaN-bewusste sign_flips weiter unten). Nur Warning-Unterdrückung,
    # keine numerische Änderung (P2-Konsistenz: exakt 0 Abweichungen).
    with np.errstate(invalid="ignore", divide="ignore"):
        d = (cache["ma"][(tf, pair[0])] - cache["ma"][(tf, pair[1])]) / cache["ma"][(tf, 200)] * 100.0
    return d, T + M2_DT_MS[tf]

def cross_events(times1m, price, tf, pair):
    """Kreuzungsereignisse auf einem 1m-Pfad (Null-Konstruktion, M2-identisch).
    Returns (t_close, dirn)."""
    cache = build_ma_cache(times1m, price, [tf])
    d, t_close = delta_series(cache, tf, pair)
    ch, dirn = sign_flips(d)
    return t_close[ch], dirn

def real_events(D, tf, pair):
    """Reale Kreuzungsereignisse aus dem M2-Produkt (tf_features): (t_close = Open + dt, dirn)."""
    dser, tt = tf_series(D, tf, pair)
    ch, dirn = sign_flips(dser)
    return tt[ch] + M2_DT_MS[tf], dirn

def sig72_series(price1m, idx):
    """σ_72h (D-16) je 1m-Index: Std der letzten 30 72h-Returns, Quotient neuer/älter−1.
    NaN, falls idx < 30×72h-Bars."""
    idx = np.asarray(idx, dtype=np.int64)
    out = np.full(len(idx), np.nan)
    v = idx >= SIG_LOOKBACK_BARS
    if v.any():
        offs = (np.arange(R72_LOOKBACK, dtype=np.int64)[None, :] * H_72B)
        base = idx[v]
        vals = price1m[base[:, None] - offs]
        r = vals[:, :-1] / vals[:, 1:] - 1
        out[v] = r.std(axis=1, ddof=1)
    return out

# ---------------------------------------------------------------- Self-Tests
def self_tests():
    rng = np.random.default_rng(SEED)
    # t1: zigzag an bekannter Serie — Wendepunkt = Extrem-Index (P6)
    c = np.array([10, 10.5, 11.2, 10.4, 10.1, 10.6, 11.5, 12.6, 11.4, 11.0, 11.8])
    tp_i, tp_d = zigzag(c, 0.05)
    st("t1_zigzag_extreme_known",
       list(tp_i.tolist()) == [2, 4, 7, 9] and list(tp_d.tolist()) == [1, -1, 1, -1],
       f"tp={list(zip(tp_i.tolist(), tp_d.tolist()))} (erwartet [2,4,7,9] / [1,-1,1,-1])")
    # t2: Extrem ≠ Bestätigungsbar
    c2 = np.array([100., 110., 120., 125., 124., 118., 110.])
    tp_i2, tp_d2 = zigzag(c2, 0.05)
    st("t2_zigzag_extreme_not_confirm",
       list(tp_i2.tolist()) == [3] and list(tp_d2.tolist()) == [1],
       f"tp={list(zip(tp_i2.tolist(), tp_d2.tolist()))} (erwartet [3]/[1] — Extrem, NICHT Bestätigungsbar 5)")
    # t3: sign_flips an bekannter Serie + NaN-Bewusstsein
    d = np.array([-1.0, -0.5, 0.2, 0.9, -0.3, -0.8, 0.1])
    ch, dirn = sign_flips(d)
    st("t3_sign_flips_known", list(ch.tolist()) == [2, 4, 6] and list(dirn.tolist()) == [1, -1, 1],
       f"ch={ch.tolist()} dir={dirn.tolist()}")
    dnan = np.array([np.nan, np.nan, -1.0, 0.2, 0.9])
    chn, dirn_n = sign_flips(dnan)
    st("t3b_sign_flips_nan_aware", list(chn.tolist()) == [3] and list(dirn_n.tolist()) == [1],
       f"ch={chn.tolist()} (NaN-Grenze = keine Kreuzung; erste gültige Wende = 3)")
    # t4: Fenster-Einheiten (24 h = 1.440 1m-Bars) + Fenster-Mittel
    st("t4_window_units", A0_W_MS == 86_400_000 and A0_W_BARS == 1440,
       f"A0_W_MS={A0_W_MS} (24 h = 86.4 Mio ms), A0_W_BARS={A0_W_BARS}")
    x = np.arange(2000, dtype=np.float64)
    cs = np.zeros(2001); np.cumsum(x, out=cs[1:])
    i = 1500
    st("t4b_window_mean_at",
       np.isclose(window_mean_at(cs, np.array([i]), A0_W_BARS)[0], x[i - A0_W_BARS + 1: i + 1].mean(), rtol=1e-12),
       "")
    # t5: Kreuzungszählung im 24h-Fenster (vektoriert)
    tt = np.array([0, 30, 60, 90, 1500]) * 60_000
    cum = np.cumsum(np.ones(len(tt), dtype=np.int32))
    w = A0_W_MS
    n1 = int(count_crossings_window(cum, tt, np.array([w]), w)[0])          # [0, 24h]: 4 Kreuzungen
    n2 = int(count_crossings_window(cum, tt, np.array([(91 + 1440) * 60_000]), w)[0])  # nur 1500 min
    st("t5_cross_window_24h", n1 == 4 and n2 == 1, f"n1={n1} (erwartet 4), n2={n2} (erwartet 1)")
    # t6: Ausschlusszone (sortierte Kandidaten; ±12h geschlossen)
    t0 = 1_700_000_000_000
    d_ms = EXCL_H * 3_600_000
    tp = np.array([t0])
    cand = np.array([t0 - 13 * 3_600_000, t0 - d_ms + 1, t0, t0 + 11 * 3_600_000, t0 + d_ms + 1, t0 + 100 * 3_600_000])
    surv, viol = exclude_near(tp, cand, d_ms)
    st("t6_exclusion_zone", surv.tolist() == [True, False, False, False, True, True] and viol == 0,
       f"surv={surv.tolist()} viol={viol}")
    # t7: depth = gröbste bestätigte Stufe (P3) an handgebauter has-Matrix
    has = np.array([[1, 0, 1, 0, 0, 0, 1],
                    [1, 0, 0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0, 0],
                    [0, 1, 0, 0, 0, 0, 0]], dtype=bool)
    dep = depth_from_has(has)
    st("t7_depth_coarsest", list(dep.tolist()) == [7, 1, 0, 2],
       f"depth={dep.tolist()} (erwartet [7,1,0,2] = 1d/15m/keine/30m)")
    # t8: Kausalität — Preisänderungen NACH t lassen Features/Events vor t unverändert
    t1 = 1_514_764_800_000 + np.arange(3000) * 60_000   # 2018-01-01 00:00 UTC, minütlich
    p = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.001, 3000)))
    T1, D1 = cross_events(t1, p, "5m", (2, 5))
    p2 = p.copy(); p2[2900:] *= 1.05
    T2, D2 = cross_events(t1, p2, "5m", (2, 5))
    cut = int(t1[2900])
    m1 = T1 < cut; m2 = T2 < cut
    st("t8_causality",
       bool(np.array_equal(T1[m1], T2[m2])) and bool(np.array_equal(D1[m1], D2[m2])),
       f"Events vor Cut: {int(m1.sum())} vs {int(m2.sum())}")
    # t9: resample kalendergerecht + rückwärts-SMA (M2-identisch)
    t1s = 1_514_764_800_000 + np.arange(100) * 60_000
    c1s = np.arange(1, 101, dtype=np.float64)
    T5, C5 = resample_completed(t1s, c1s, 300_000)
    m5 = sma(C5, 4)
    st("t9_resample_calendar",
       T5[0] == 1_514_764_800_000 and T5[1] == 1_514_764_800_000 + 300_000
       and C5[0] == 5.0 and C5[3] == 20.0 and np.isnan(m5[2]) and np.isclose(m5[3], 12.5),
       "")
    # t10: pct_rank Uniformität
    u = rng.uniform(0, 1, 100_000)
    ranks = pct_rank(u, u)
    st("t10_pct_rank", abs(float(np.mean(ranks)) - 0.5) < 0.01 and ranks.min() >= 0 and ranks.max() <= 1,
       f"mean={ranks.mean():.4f}")
    # t11: Block-Bootstrap erhält Mittelwert (lockere Toleranz)
    rets = rng.standard_normal(50_000)
    L = 1000
    blks = np.random.default_rng(7).integers(0, (len(rets) - L) // L + 1, 100) * L
    sample = np.concatenate([rets[bl:bl + L] for bl in blks])
    st("t11_boot_mean", abs(sample.mean() - rets.mean()) < 0.05, f"{sample.mean():.4f} vs {rets.mean():.4f}")
    # t12: GARCH-Fit plausibel
    rg = rng.standard_normal(20_000)
    w0 = 1e-4; a0, b0 = 0.1, 0.85
    h = w0 / (1 - a0 - b0); r2 = 0.0; rr = np.empty(len(rg))
    for t in range(len(rg)):
        rr[t] = np.sqrt(h) * rg[t]
        h = w0 + a0 * r2 + b0 * h; r2 = rr[t] ** 2
    w, a, b = fit_garch11(rr, max_iter=100)
    st("t12_garch_fit", 0 < a < 0.5 and 0 < b < 0.999 and a + b < 0.999,
       f"w={w:.2e} a={a:.3f} b={b:.3f} (truth a=0.10 b=0.85, grob)")
    # t13: window_maxmin_at
    p = rng.standard_normal(3000) + 10
    H = 100
    idx = np.arange(0, 2500, 25)
    mx, mn = window_maxmin_at(p, idx, H)
    st("t13_window_maxmin",
       all(np.isclose(mx[j], p[idx[j] + 1: idx[j] + 1 + H].max()) for j in range(0, 40, 4))
       and all(np.isclose(mn[j], p[idx[j] + 1: idx[j] + 1 + H].min()) for j in range(0, 40, 4)), "")
    # t14: episode_starts — gleiche Richtung <= 1h = 1 Episode; Repräsentant = erstes Ereignis
    w1h = 3_600_000
    t_ev = np.array([0, 30, 50, 100, 400, 420, 900], dtype=np.int64) * 60_000  # min->ms
    drn = np.array([1, 1, 1, 1, -1, -1, 1])
    # up: 0,30,50,100 (Lücken 30/20/50 min <= 1h -> 1 Episode, Start 0); 900 (Lücke 480 min -> neu)
    # dn: 400,420 (Lücke 20 min -> 1 Episode, Start 400)
    stt = episode_starts(t_ev, drn, w1h)
    st("t14_episode_starts", list(stt.tolist()) == [0, 4, 6],
       f"starts={stt.tolist()} (erwartet [0,4,6] = up@0, dn@400min, up@900min)")
    # t15: Einheiten-Check A0 — TP- und Kontroll-Fenster identisch (24h, endend am Zeitstempel)
    st("t15_a0_units", A0_W_MS == 24 * 3_600_000 and A0_W_BARS == 24 * 60,
       f"A0_W_MS={A0_W_MS} A0_W_BARS={A0_W_BARS} (beide Seiten gleicher Codepfad window_stats/cross_stats)")
    n_ok = sum(s["ok"] for s in SELFTESTS)
    print(f"Self-Tests: {n_ok}/{len(SELFTESTS)} bestanden", flush=True)
    return all(s["ok"] for s in SELFTESTS)

# ---------------------------------------------------------------- Daten
def load_data():
    t1m = np.load(os.path.join(DATA, "BTCUSDT_1m.npy"))
    times1m = t1m[:, 0].astype(np.int64)
    price1m = t1m[:, 1].astype(np.float64)
    cn = json.load(open(os.path.join(M2, "column_names.json")))
    idx = {}
    for tf in TF_BARS:
        pref = tf + "."
        names = [n for n in cn if n.startswith(pref)]
        pos = {n[len(pref):]: k for k, n in enumerate(names)}
        idx[tf] = pos
    def col(tf, name):
        i = idx[tf][name]
        assert i < 43, (tf, name, i)
        return i
    C15 = col("15m", "C"); D50_15 = col("15m", "d50"); D100_15 = col("15m", "d100")
    V5_15 = col("15m", "v5")
    pair_cols = {}
    for tf in TF_BARS:
        pair_cols[tf] = {f"{a}_{b}": col(tf, f"D{a}_{b}") for a, b in PAIRS}
    tf_feats = {}; tf_times = {}
    for tf in TF_BARS:
        f = np.load(os.path.join(M2, "tf_features", f"{tf}.npy"), mmap_mode="r")
        need = set(pair_cols[tf].values())
        if tf == "15m":
            need |= {C15, D50_15, D100_15, V5_15}
        order = sorted(need)
        arr = np.ascontiguousarray(f[:, order])
        posmap = {c: order.index(c) for c in order}
        tf_feats[tf] = {"arr": arr, "posmap": posmap}
        tf_times[tf] = np.load(os.path.join(M2, "tf_features", f"{tf}_times.npy")).astype(np.int64)
        del f
    raw = {}
    for tf in A0_TF_TARGETS:
        d = np.load(os.path.join(DATA, f"BTCUSDT_{tf}.npy"))
        raw[tf] = (d[:, 0].astype(np.int64), d[:, 1].astype(np.float64))
    d1h = np.load(os.path.join(DATA, "BTCUSDT_1h.npy"))
    t1h_raw = d1h[:, 0].astype(np.int64); c1h_raw = d1h[:, 1].astype(np.float64)
    return dict(times1m=times1m, price1m=price1m, tf_feats=tf_feats, tf_times=tf_times,
                raw=raw, t1h_raw=t1h_raw, c1h_raw=c1h_raw,
                C15=C15, D50_15=D50_15, D100_15=D100_15, V5_15=V5_15,
                pair_cols=pair_cols, n1m=len(price1m))

def tf_series(D, tf, pair):
    """Δ-Serie (M2-Produkt) + Zeitgitter (Kerzen-Opens) eines TFs."""
    ft = D["tf_feats"][tf]
    c = D["pair_cols"][tf][pair]
    dser = ft["arr"][:, ft["posmap"][c]].astype(np.float64)
    return dser, D["tf_times"][tf]

# ---------------------------------------------------------------- Phase A0
def phase_a0(D):
    times1m, n1m = D["times1m"], D["n1m"]
    price1m = D["price1m"]
    sel_idx = np.where((times1m >= SEL_START) & (times1m < SEL_END))[0]
    sel_t0, sel_t1 = int(sel_idx[0]), int(sel_idx[-1])

    # D-R3-4 (Defekt-Korrektur, Record): Grösse der letzten Bewegung (t-messbar, kausal):
    # |24h-Return| bis zum Zeitstempel (t−dt-Konvention). Referenz-Tertile auf der GESAMTEN
    # Selektion (praegeregisterter Bezug, keine Auswahl).
    def move24(i_idx):
        i0 = np.clip(i_idx - A0_W_BARS, 0, len(price1m) - 1)
        ok = (i_idx - i0) >= A0_W_BARS
        out = np.full(len(i_idx), np.nan)
        out[ok] = np.abs(price1m[i_idx[ok]] / price1m[i0[ok]] - 1.0)
        return out
    i_ref = np.arange(max(sel_t0, A0_W_BARS), sel_t1 + 1)
    mv_ref = np.abs(price1m[i_ref] / price1m[i_ref - A0_W_BARS] - 1.0)
    edges_mv = np.quantile(mv_ref, [1/3, 2/3])

    # Cross-Zähler (Cumsum) je Trigger-TF + Paar (Kreuzungs-Zeit = Open + dt)
    cross_cum = {}
    for tf in TRIG_TFS:
        for a, b in PAIRS:
            dser, tt = tf_series(D, tf, f"{a}_{b}")
            ch, _ = sign_flips(dser)
            ind = np.zeros(len(dser), dtype=np.int32)
            ind[ch] = 1
            cross_cum[(tf, f"{a}_{b}")] = (np.cumsum(ind), tt + M2_DT_MS[tf])

    # 15m-Deskriptoren auf 1m-Gitter — letzte ABGESCHLOSSENE 15m-Kerze (t−dt, kein Look-Ahead)
    t15 = D["tf_times"]["15m"]; ft15 = D["tf_feats"]["15m"]
    C15v = ft15["arr"][:, ft15["posmap"][D["C15"]]]
    D50v = ft15["arr"][:, ft15["posmap"][D["D50_15"]]]
    D100v = ft15["arr"][:, ft15["posmap"][D["D100_15"]]]
    V5v = ft15["arr"][:, ft15["posmap"][D["V5_15"]]]
    # F-R4-2 (Runde 4, OOS-Disziplin): Ränge/Schwellen NUR aus der Selektion (2018-03 → 2024-12) —
    # vorher über die volle Historie (inkl. OOS 2025/26) → „OOS unangetastet" stimmte nicht ganz.
    # Semantik: jede Zeile wird gegen die SELEKTIONS-Referenz gerankt (OOS nicht im Referenz-Set).
    sel_mask1m = (times1m >= SEL_START) & (times1m < SEL_END)
    sel_mask15 = (t15 >= SEL_START) & (t15 < SEL_END)
    c_rank = pct_rank(C15v[sel_mask15], C15v)          # Rang je Zeile GEGEN Selektions-Referenz
    zone = np.minimum(np.abs(D50v), np.abs(D100v))
    z_rank = pct_rank(zone[sel_mask15], zone)          # dito (Zonen-Nähe)
    pos15 = np.clip(np.searchsorted(t15, times1m - M2_DT_MS["15m"], side="right") - 1, 0, len(C15v) - 1)
    c_rank_g = c_rank[pos15].astype(np.float64); z_rank_g = z_rank[pos15].astype(np.float64)
    v5_g = (V5v[pos15] > 0).astype(np.float64)

    # 1h-σ (letzte 30 1h-Returns) für Stratifizierung (vektoriert)
    c1h_raw = D["c1h_raw"]; t1h_raw = D["t1h_raw"]
    r1h = c1h_raw[1:] / c1h_raw[:-1] - 1
    nr = len(r1h); W = 30
    cs1 = np.zeros(nr + 1); np.cumsum(r1h, out=cs1[1:])
    cs2 = np.zeros(nr + 1); np.cumsum(r1h * r1h, out=cs2[1:])
    jj = np.arange(W, nr + 1)
    mean_w = (cs1[jj] - cs1[jj - W]) / W
    var_w = np.clip((cs2[jj] - cs2[jj - W]) / W - mean_w * mean_w, 0.0, None)
    sig1h = np.full(len(c1h_raw), np.nan)
    sig1h[jj] = np.sqrt(var_w)
    ok = ~np.isnan(sig1h)
    # F-R4-2: Tertile NUR aus Selektion (OOS 2025/26 unangetastet, D-21)
    sel_mask1h = (t1h_raw >= SEL_START) & (t1h_raw < SEL_END)
    edges_sig = np.quantile(sig1h[ok & sel_mask1h], [1/3, 2/3])
    edges_c = np.quantile(c_rank_g[sel_mask1m], [1/3, 2/3])
    sig_map = np.zeros(len(c1h_raw), dtype=np.int8)
    sig_map[ok] = np.digitize(sig1h[ok], edges_sig)
    pos1h = np.clip(np.searchsorted(t1h_raw, times1m - M2_DT_MS["1h"], side="right") - 1, 0, len(sig_map) - 1)
    sig_rank_g = sig_map[pos1h]

    # Wendepunkte je Zoomstufe (P6: Index des EXTREMS, nicht der Bestätigungsbar)
    # F-R4-2: Zigzag-Schwelle = Std der Returns NUR in der Selektion (OOS unangetastet, D-21)
    def _frac_scale(tf):
        tt_s, cc_s = D["raw"][tf]
        m_sel = (tt_s[1:] >= SEL_START) & (tt_s[:-1] < SEL_END)
        rets_sel = cc_s[1:][m_sel] / cc_s[:-1][m_sel] - 1.0
        return float(np.std(rets_sel, ddof=1))

    results = {}
    tp_all = []
    for tf in A0_TF_TARGETS:
        tt, cc = D["raw"][tf]
        frac = ZIGZAG_K * _frac_scale(tf)
        tp_i, tp_d = zigzag(cc, frac)
        msel = (tt[tp_i] >= SEL_START) & (tt[tp_i] < SEL_END)
        tp_i, tp_d = tp_i[msel], tp_d[msel]
        frac2 = ZIGZAG_K_SENS * _frac_scale(tf)
        tp_i2, _ = zigzag(cc, frac2)
        m2 = (tt[tp_i2] >= SEL_START) & (tt[tp_i2] < SEL_END)
        results[tf] = {"n_tp_k3": int(len(tp_i)), "n_high_k3": int((tp_d == 1).sum()),
                       "n_low_k3": int((tp_d == -1).sum()), "n_tp_k2_sens": int(len(tp_i2[m2]))}
        for i, d_ in zip(tp_i, tp_d):
            tp_all.append((int(tt[i]), "high" if d_ == 1 else "low", tf))
    tp_t_raw = np.array([x[0] for x in tp_all], dtype=np.int64)
    order_tp = np.argsort(tp_t_raw, kind="stable")
    tp_t = tp_t_raw[order_tp]
    tp_kind = np.array([tp_all[k][1] for k in order_tp])
    tp_scale = np.array([tp_all[k][2] for k in order_tp])

    # Fenster-Statistiken (identische Konstruktion auf beiden Seiten — P7):
    # Kreuzungszählung [t−24h, t] + Fenster-Mittel (24h = 1440 1m-Bars) endend am Zeitstempel
    def prefix(x):
        cs = np.empty(len(x) + 1); cs[0] = 0.0; np.cumsum(x, out=cs[1:]); return cs
    cs_cr = prefix(c_rank_g); cs_zr = prefix(z_rank_g); cs_v5 = prefix(v5_g)

    def window_stats(i_idx):
        return (window_mean_at(cs_cr, i_idx, A0_W_BARS),
                window_mean_at(cs_zr, i_idx, A0_W_BARS),
                window_mean_at(cs_v5, i_idx, A0_W_BARS))

    def cross_stats(t_end):
        x1 = np.zeros(len(t_end)); x5 = np.zeros(len(t_end))
        for a, b in PAIRS:
            cum, ttg = cross_cum[("1m", f"{a}_{b}")]
            x1 += count_crossings_window(cum, ttg, t_end, A0_W_MS)
            cum, ttg = cross_cum[("5m", f"{a}_{b}")]
            x5 += count_crossings_window(cum, ttg, t_end, A0_W_MS)
        return x1, x5

    i_ends = last_close_idx(times1m, tp_t)
    x1, x5 = cross_stats(tp_t)
    cr_win, zr_win, v5_win = window_stats(i_ends)
    tp_stats = np.column_stack([x1, x5, cr_win, zr_win, v5_win])
    # (tp_kind/tp_scale stehen oben bereits in tp_t-Reihenfolge — tp_stats ↔ tp_t konsistent)

    def dist(x):
        if len(x) == 0:
            return None
        return {"n": int(len(x)), "p10": round(float(np.percentile(x, 10)), 4),
                "med": round(float(np.median(x)), 4), "p90": round(float(np.percentile(x, 90)), 4)}

    # Kontrollgruppe je Zoomstufe (Claude-Review P4/P5/P7-Fix; WP-006 §5-A0):
    # KANDIDATEN SORTIERT (P5: searchsorted setzt sortierte Daten voraus); Fenster-Statistik
    # identisch zur TP-Seite (P7).
    # D-R3-4 (Defekt-Korrektur, Record, VOR Befund): Sperrzone SKALENEIGEN — Breite =
    # ½ × mediane Lauf-Länge der Skala (medianer Abstand aufeinanderfolgender TPs derselben
    # Skala, gleicher Zigzag), Floor ±1h. Rationale: ein Kontrollpunkt innerhalb einer typischen
    # Lauf-Länge um einen TP liegt in/um das Ereignis → Muster feuert mechanisch (Auffächerung
    # der MAs nach starker Bewegung). Zuvor einheitlich ±12h (EXCL_H) → auf 5m (≈3,3k TPs/Jahr ×
    # 24h ≈ 100 % Abdeckung) Überlebende = ruhigster Markt (≈2,2 %) = Sperrzonen-Artefakt; der
    # Lift 61/3,8/1,1/1,0 trackte exakt den Überleibenden-Anteil 2,2 %/12,8 %/48 %/95,6 %
    # (Vergleichsdefekt, kein Signal). Faktor ½ praegeregistriert (nicht an Lift angepasst).
    EXCL_FRAC = 1/2
    MIN_EXCL_MS = 3_600_000                      # Floor ±1h
    ctrl_by_scale = {}
    for tf in A0_TF_TARGETS:
        tt, cc = D["raw"][tf]
        frac_s = ZIGZAG_K * _frac_scale(tf)        # F-R4-2: Std nur aus Selektion
        tps_s, _ = zigzag(cc, frac_s)
        m_s = (tt[tps_s] >= SEL_START) & (tt[tps_s] < SEL_END)
        tp_t_s = np.sort(tt[tps_s[m_s]])
        # D-R3-4: skalen-eigene Sperrzone aus der TP-Dichte der Skala (strukturell, vor Pattern-Rate)
        gaps = np.diff(tp_t_s)
        med_run_ms = float(np.median(gaps)) if len(gaps) else 0.0
        Dms_tf = max(int(EXCL_FRAC * med_run_ms), MIN_EXCL_MS)
        rng_s = np.random.default_rng(SEED * 100 + TF_BARS[tf])
        cand_s = np.sort(rng_s.choice(np.arange(sel_t0, sel_t1 + 1),
                                      size=min(2_000_000, sel_t1 - sel_t0 + 1), replace=False))
        cand_t_s = times1m[cand_s]
        surv, viol = exclude_near(tp_t_s, cand_t_s, Dms_tf)
        n_surv = int(surv.sum())
        pool_n = int(len(cand_t_s))
        info = {"n_tp": int(len(tp_t_s)),
                # F-R4b-2 (Runde 4b): Jahre als FLOAT (6.83), nicht ganzzahlig abgerundet (6)
                "tp_per_year": round(len(tp_t_s) / max(1e-9, (SEL_END - SEL_START) / 31_557_600_000), 1),
                "cand_pool": pool_n, "survivors": n_surv,
                "time_share_remaining": round(n_surv / max(1, pool_n), 4),
                "excl": {
                    "rule": "D-R3-4: ±(½ × mediane Lauf-Länge der Skala, Floor 1h) um TPs DERSSELBEN Skala",
                    "med_run_h": round(med_run_ms / 3_600_000, 2),
                    "width_h": round(Dms_tf / 3_600_000, 2),
                    "coverage_est_share": round(len(tp_t_s) * 2 * Dms_tf / max(1, SEL_END - SEL_START), 4),
                    "note": "time_share_remaining = Anteil der Zeit, der nach dem Ausschluss übrig bleibt "
                            "(Pool = uniforme Zeitstichprobe); Alte Regel ±12h: 5m ≈ 0,022 / 15m ≈ 0,128 / "
                            "1h ≈ 0,48 / 1d ≈ 0,956 → Kontrollgruppe 5m = ruhigster Markt (Artefakt)"},
                "excl_violations": int(viol),
                "feasible": bool(n_surv >= MIN_CTRL)}
        if not info["feasible"]:
            info["note"] = ("TP-Dichte zu hoch für TP-freie Zeitpunkte — strikte Fehlalarmrate auf "
                            "dieser Stufe nicht messbar (deskriptiver Befund, kein Claim)")
            ctrl_by_scale[tf] = info
            continue
        cand_s = cand_s[surv]
        cand_t_s = cand_t_s[surv]
        # Laufzeit-Check (P5): Stichprobe 200 Überlebende — alle ≥ Breite von jedem TP (unabhängige Rechnung)
        idx_chk = np.linspace(0, len(cand_s) - 1, min(200, len(cand_s))).astype(np.int64)
        cchk = cand_t_s[idx_chk]
        j0 = np.searchsorted(tp_t_s, cchk, side="left")   # erster TP ≥ cchk
        d_chk = np.full(len(cchk), np.inf)
        has_prev = j0 > 0
        d_chk[has_prev] = np.abs(cchk[has_prev] - tp_t_s[j0[has_prev] - 1])
        has_next = j0 < len(tp_t_s)
        d_chk[has_next] = np.minimum(d_chk[has_next], np.abs(tp_t_s[j0[has_next]] - cchk[has_next]))
        info["excl_spot_violations"] = int((d_chk < Dms_tf).sum())
        # Fenster-Statistik (P7: identisch zur TP-Seite)
        i_ctrl = last_close_idx(times1m, cand_t_s)
        cr, zr, v5v = window_stats(i_ctrl)
        x1c, x5c = cross_stats(cand_t_s)
        # D-R3-4: Grösse der letzten Bewegung (t-messbar) für Matching + Balance-Tabelle
        mv_c_all = move24(i_ctrl)
        # stratifizierte Teilmenge (D-R3-4: Jahr × C-Tertile [Fenster] × σ1h-Tertile [t-messbar]
        # × Bewegungstertile [t-messbar, neu])
        year_c = iso_years(cand_t_s)
        cbin_c = np.digitize(cr, edges_c)
        sbin_c = sig_rank_g[cand_s]
        mbin_c = np.digitize(np.nan_to_num(mv_c_all, nan=0.0), edges_mv)
        rows_tf = np.where(tp_scale == tf)[0]
        year_tp_s = iso_years(tp_t[rows_tf])
        cbin_tp_s = np.digitize(tp_stats[rows_tf, 2], edges_c)
        sbin_tp_s = sig_rank_g[i_ends[rows_tf]]
        mv_tp_s = move24(i_ends[rows_tf])
        mbin_tp_s = np.digitize(np.nan_to_num(mv_tp_s, nan=0.0), edges_mv)
        cell_tp = {}
        for y, c_, s_, m_ in zip(year_tp_s, cbin_tp_s, sbin_tp_s, mbin_tp_s):
            key = (int(y), int(c_), int(s_), int(m_))
            cell_tp[key] = cell_tp.get(key, 0) + 1
        keys = list(cell_tp.keys())
        weights = np.array([cell_tp[k] for k in keys], dtype=np.float64)
        weights /= weights.sum()
        alloc = np.round(weights * N_CONTROL).astype(int)
        parts = []
        for k, n_want in zip(keys, alloc):
            m = (year_c == k[0]) & (cbin_c == k[1]) & (sbin_c == k[2]) & (mbin_c == k[3])
            pool = cand_s[m]
            if len(pool) == 0:
                continue
            parts.append(rng_s.choice(pool, size=min(len(pool), int(n_want)), replace=False))
        ctrl = np.sort(np.concatenate(parts))[:N_CONTROL] if parts else np.sort(cand_s)[:MIN_CTRL]
        info["n_control"] = int(len(ctrl))
        ctrl_i = np.searchsorted(cand_s, ctrl)
        info["pattern_rate_ctrl"] = round(float(((x1c[ctrl_i] >= 5) & (cr[ctrl_i] >= 2/3)).mean()), 4)
        # D-R3-3: Triviality-Check der >=5-Schwelle — marginale Raten im Basis-Pool (TP-freie
        # Kandidaten, t-messbar). Wenn p_cross1m_ge5 hoch ist, ist die Schwelle trivial erfüllt
        # und das Muster reduziert sich auf den C-Rang (=Volatilitaets-Proxy).
        info["marginal_pool"] = {
            "n_pool": int(len(x1c)),
            "p_cross1m_ge5": round(float((x1c >= 5).mean()), 4),
            "p_crank_ge2of3": round(float((cr >= 2/3).mean()), 4),
            "p_both": round(float(((x1c >= 5) & (cr >= 2/3)).mean()), 4),
        }
        info["stats"] = {"cross_1m": dist(x1c[ctrl_i]), "cross_5m": dist(x5c[ctrl_i]),
                         "fan_c15m_rank": dist(cr[ctrl_i]), "zone_15m_rank": dist(zr[ctrl_i]),
                         "angle_v5_up_share": dist(v5v[ctrl_i])}
        year_ctrl = iso_years(cand_t_s[ctrl_i])
        # D-R3-4: Balance-Tabelle — ist die Kontrollgruppe im Mittel ruhiger als die TPs?
        # (C-Tertile, σ-Tertile, Jahr, Grösse der letzten Bewegung = |24h-Return|)
        def _terc(x):
            return [round(float((x == b).mean()), 4) for b in range(3)]
        def _year_share(arr):
            ys = sorted(set(arr.tolist()))
            return {str(int(y)): round(float((arr == y).mean()), 4) for y in ys}
        info["balance"] = {
            "note": ("Balance-Tabelle (D-R3-4): TP vs Kontrolle. mv = |24h-Return| bis Zeitstempel "
                     "(t-messbar). Wenn Kontrolle in mv_Tertilen/Jahr/C/σ deutlich ruhiger ist, "
                     "war das Matching gescheitert (Vergleichsdefekt, nicht Signal)."),
            "n_tp": int(len(year_tp_s)), "n_ctrl": int(len(ctrl)),
            "tp":   {"year_share": _year_share(year_tp_s),
                     "c_tercile_share": _terc(cbin_tp_s), "sig_tercile_share": _terc(sbin_tp_s),
                     "mv_tercile_share": _terc(mbin_tp_s),
                     "mv24h_med": round(float(np.nanmedian(mv_tp_s)), 5) if len(mv_tp_s) else None},
            "ctrl": {"year_share": _year_share(year_ctrl),
                     "c_tercile_share": _terc(cbin_c[ctrl_i]), "sig_tercile_share": _terc(sbin_c[ctrl_i]),
                     "mv_tercile_share": _terc(mbin_c[ctrl_i]),
                     "mv24h_med": round(float(np.nanmedian(mv_c_all[ctrl_i])), 5) if len(mv_c_all) else None},
        }
        by_y = {}
        for y in sorted(set(year_tp_s.tolist())):
            mty = year_tp_s == y
            mcy = year_ctrl == y
            if mty.sum() < 10 or mcy.sum() < 30:
                continue
            by_y[int(y)] = {
                "n_tp": int(mty.sum()),
                "tp_cross1m_med": round(float(np.median(tp_stats[rows_tf[mty], 0])), 2),
                "ctrl_cross1m_med": round(float(np.median(x1c[ctrl_i[mcy]])), 2),
                "tp_pattern_rate": round(float(((tp_stats[rows_tf[mty], 0] >= 5)
                                                & (tp_stats[rows_tf[mty], 2] >= 2/3)).mean()), 4),
                "ctrl_pattern_rate": round(float(((x1c[ctrl_i[mcy]] >= 5)
                                                  & (cr[ctrl_i[mcy]] >= 2/3)).mean()), 4),
            }
        info["by_year"] = by_y
        ctrl_by_scale[tf] = info

    m_high = tp_kind == "high"; m_low = tp_kind == "low"
    pat_by_scale = {}
    for tf in A0_TF_TARGETS:
        info = ctrl_by_scale[tf]
        mt = tp_scale == tf
        tp_rate = round(float(((tp_stats[mt, 0] >= 5) & (tp_stats[mt, 2] >= 2/3)).mean()), 4) if mt.sum() else None
        if info["feasible"]:
            crt = info["pattern_rate_ctrl"]
            pat_by_scale[tf] = {"n_tp": int(mt.sum()), "n_control": info["n_control"],
                                "tp": tp_rate, "control": crt,
                                "lift": round(tp_rate / max(crt, 1e-9), 3) if (tp_rate is not None and crt) else None,
                                "by_year": info["by_year"]}
        else:
            pat_by_scale[tf] = {"n_tp": int(mt.sum()), "control": None, "lift": None,
                                "tp": tp_rate, "note": info["note"]}
    return {
        "note": ("Deskription (kein gezählter Test). Selektion 2018-03→2024-12. "
                 "Muster = deskriptive Definition (cross_1m≥5 & C-15m-Fenster oberes Tertile) — "
                 "Hypothesen für Phase A/C/D, NIE ein Beleg (WP-006 A0); Schwelle nicht bindend (D-39-Familie). "
                 "Wendepunkt = Extrem-Index (P6). "
                 "D-R3-4 (DEFEKT-KORREKTUR, Record, VOR Befund — keine neue Variante): Die alte Sperrzone "
                 "(±12h um TPs derselben Skala) deckte auf 5m (≈3,3k TPs/Jahr) ≈98 % der Zeit ab → "
                 "Kontrollgruppe 5m = ruhigster Markt (2,2 % Überlebende); der Lift 61/3,8/1,1/1,0 trackte "
                 "exakt den Überleibenden-Anteil 2,2 %/12,8 %/48 %/95,6 % = Sperrzonen-/Vergleichs-Artefakt "
                 "('Wendepunkte passieren nicht in ruhigen Märkten' + mechanische MA-Auffächerung nach "
                 "starker Bewegung), KEIN Signal. Korrektur: (a) Sperrzone skalen-eigen "
                 "(±½ × mediane Lauf-Länge der Skala, Floor 1h, praegeregistriert); (b) Matching zusätzlich "
                 "auf die Grösse der letzten Bewegung (|24h-Return|, t-messbar); (c) Balance-Tabelle + "
                 "verbleibender Zeitanteil je Skala im Report. Triviality (D-R3-3): p_cross1m_ge5 = 1.0 "
                 "(TP & Pool, alle Skalen) → Muster = faktisch 'C-Rang ≥ oberes Tertile'. "
                  "RUNDE 4 (FAZIT, Review): A0 = WEDER HYPOTHESE NOCH GEGENBELEG — 24h-Fenster für 5m-Wenden "
                  "(mediane Lauf-Länge 1.25 h) viel zu lang (≈19 Wendepunkte im Fenster, Kontrast eingebaut "
                  "klein); Restungleichheit mv24h_Median +17 % (TP 0.0274 vs. Kontrolle 0.0233) → Lift 1.16 "
                  "liegt im Bereich der Restungleichheit; Unterschied konzentriert auf 2018–2021 "
                  "(2021: 0.651 vs. 0.508; 2018: 0.581 vs. 0.511), ab 2022 ≈ 0 (2022: +1.8 pp; "
                  "2023/24: ±0.0 pp); Jahresmix-Residual (2021: 25.4 % vs. 20.5 % — in sehr volatilen "
                  "Zellen wenig wendepunktfreie Zeit). NICHT WEITER AUSBAUEN (keine Varianten — Weg ins "
                  "Rauschen). F-R4-1: tp_per_year-Fix (Faktor 10: 5m 4.309,7/Jahr statt 339,7; 1d 18,7 statt "
                  "1,6). F-R4-2: Ränge/Tertile/Zigzag-Std jetzt NUR aus Selektion (OOS 2025/26 unangetastet, "
                  "D-21) → TP-Menge neu (5m: 25.858 statt ≈23.100), Lifts neu (5m 1.161 · 15m 1.028 · 1h "
                  "1.022 · 1d 1.031). F-R4b-2 (Runde 4b): tp_per_year mit Float-Jahren (6.83 statt "
                   "ganzzahlig 6) → 5m ≈ 3.786/Jahr, 1d ≈ 16.4/Jahr. "
                   "RUNDE 4b (ABSCHLUSS-GRUND, Review): A0 ist damit ABGESCHLOSSEN. Begründung = "
                   "C-Terzil-Balance (control_by_scale.*.balance.c_tercile_share): das obere C-Tertile "
                   "liegt bei den Wendepunkten (5m) auf 0.5006, in der Kontrolle auf 0.4312 — das sind "
                   "exakt die beiden Mustertreffer-Raten, und Lift 1.161 = ihr Verhältnis (0.5006/0.4312). "
                   "Das Matching hat also gerade bei der MUSTER-VARIABLE (C-Rang) nicht gegriffen: in sehr "
                   "volatilen Zellen (v. a. 2021) gibt es kaum wendepunktfreie Zeit, die die Kontrolle "
                   "befüllen würde → TP- und Kontroll-Pool unterscheiden sich dort systematisch. "
                   "NICHT WEITER AUSBAUEN (keine Varianten)."),
        "params": {"zigzag_k": ZIGZAG_K, "zigzag_k_sens": ZIGZAG_K_SENS, "a0_window_h": A0_W_H,
                   "a0_window_bars_1m": A0_W_BARS,
                   "n_control_per_scale": N_CONTROL,
                   "excl_zone_rule": "D-R3-4: ±(½ × mediane Lauf-Länge der Skala, Floor 1h) um TPs derselben Skala (zuvor: ±12h, EXCL_H)",
                   "min_control": MIN_CTRL,
                   "stratification": "D-R3-4: Jahr × C15m-Tertile (24h-Fenster) × σ1h-Tertile (t-messbar) × |24h-Return|-Tertile (t-messbar, neu)"},
        "tp_counts_by_scale": results,
        "tp_stats": {"cross_1m": dist(tp_stats[:, 0]), "cross_5m": dist(tp_stats[:, 1]),
                     "fan_c15m_rank": dist(tp_stats[:, 2]), "zone_15m_rank": dist(tp_stats[:, 3]),
                     "angle_v5_up_share": dist(tp_stats[:, 4])},
        "control_by_scale": ctrl_by_scale,
        "pattern_rate_by_scale": pat_by_scale,
        "triviality_check": {
            "note": ("Triviality-Check der >=5-Schwelle (D-R3-3): marginale Raten im Basis-Pool "
                     "(TP-freie Kandidaten, t-messbar) + TP-Seite. Wenn p_cross1m_ge5 im Pool hoch ist "
                     "(z.B. >0.5), ist die Schwelle trivial erfüllt und das Muster reduziert sich auf "
                     "den C-Rang (=Volatilitaets-Proxy) — dann eher Definition-Artefakt als Signal. "
                     "Deskriptiv, kein Test."),
            "threshold_cross_1m": 5, "threshold_c_rank": 2/3,
            "by_scale": {
                tf: {
                    "tp": {
                        "n": int((tp_scale == tf).sum()),
                        "p_cross1m_ge5": round(float((tp_stats[tp_scale == tf, 0] >= 5).mean()), 4) if (tp_scale == tf).sum() else None,
                        "p_crank_ge2of3": round(float((tp_stats[tp_scale == tf, 2] >= 2/3).mean()), 4) if (tp_scale == tf).sum() else None,
                        "p_both": pat_by_scale[tf]["tp"],
                    },
                    "pool": ctrl_by_scale[tf].get("marginal_pool"),
                } for tf in A0_TF_TARGETS
            },
        },
        "units_check": {
            "note": ("Einheiten-Check (D-R3-3): TP-Seite und Kontrollseite = identische "
                     "24h-Fenster-Statistik endend am jeweiligen Zeitstempel [t-24h, t] "
                     "(cross_1m = Kreuzungen der 1m-Paare im Fenster; C-Rang = Fenster-Mittel), "
                     "gleicher Codepfad cross_stats/window_stats (P7-Fix: Aepfel mit Aepfeln). "
                     "Self-Tests t4_window_units + t15_a0_units."),
            "window_h": A0_W_H, "window_ms": A0_W_MS, "window_bars_1m": A0_W_BARS,
        },
        "split_high_low": {
            "high": {"n": int(m_high.sum()),
                     "cross_1m_med": round(float(np.median(tp_stats[m_high, 0])), 2) if m_high.sum() else None},
            "low": {"n": int(m_low.sum()),
                    "cross_1m_med": round(float(np.median(tp_stats[m_low, 0])), 2) if m_low.sum() else None},
        },
        "tp_scale_mix": {s: int((tp_scale == s).sum()) for s in A0_TF_TARGETS},
    }

# ---------------------------------------------------------------- Phase A (real)
def _event_stats(D, T, dirn, trig_tf):
    """Kaskaden-Kennzahlen für Ereignisse. T = Ereigniszeit = Kerzen-Open + dt (Wissenszeitpunkt)."""
    times1m, price1m = D["times1m"], D["price1m"]
    n_ev = len(T)
    if n_ev == 0:
        return None
    H_ms = W_CONF_MS
    i_ev = last_close_idx(times1m, T)

    # Whipsaw (Trigger, entgegengesetzte Richtung, ≤ 6 h) + Survival (t_close-Flips)
    Wms = W_WHIP_H * 3_600_000
    whip_tot = np.zeros(n_ev, dtype=np.int32)
    surv_first = np.full(n_ev, float(W_CONF_H))
    for a, b in PAIRS:
        tfl, dirn_f = real_events(D, trig_tf, f"{a}_{b}")
        fl_up = tfl[dirn_f == 1]; fl_dn = tfl[dirn_f == -1]
        for d_, opp in ((1, fl_dn), (-1, fl_up)):
            m = dirn == d_
            if not m.any():
                continue
            Tm = T[m]
            i0 = np.searchsorted(opp, Tm, side="left")
            i1 = np.searchsorted(opp, Tm + Wms, side="right")
            whip_tot[m] += (i1 - i0)
            valid = i0 < len(opp)
            if valid.any():
                tfirst_h = (opp[i0[valid]] - Tm[valid]) / 3_600_000
                sel_idx = np.where(m)[0][valid]
                surv_first[sel_idx] = np.minimum(surv_first[sel_idx], tfirst_h)
    surv_first = np.clip(surv_first, 0, W_CONF_H)

    # Bestätigung je TF (7): has / Verzögerung
    n_conf = len(CONF_TFS)
    has = np.zeros((n_ev, n_conf), dtype=bool)
    delay = np.full((n_ev, n_conf), np.nan)
    for j, tf in enumerate(CONF_TFS):
        for a, b in PAIRS:
            tfl, dirn_f = real_events(D, tf, f"{a}_{b}")
            fl_up = tfl[dirn_f == 1]; fl_dn = tfl[dirn_f == -1]
            for d_, fl in ((1, fl_up), (-1, fl_dn)):
                m = dirn == d_
                if not m.any():
                    continue
                Tm = T[m]
                i0 = np.searchsorted(fl, Tm, side="left")
                ok = i0 < len(fl)
                if not ok.any():
                    continue
                tfirst = fl[i0[ok]]
                good = tfirst <= Tm[ok] + H_ms
                if good.any():
                    idxm = np.where(m)[0][ok][good]
                    has[idxm, j] = True
                    delay[idxm, j] = (tfirst[good] - Tm[ok][good]) / 3_600_000
    depth = depth_from_has(has)                       # P3: gröbste bestätigte Stufe
    agreement = has.sum(axis=1)
    dmax = np.where(has.any(axis=1), np.max(np.where(has, delay, -1.0), axis=1), 0.0)

    # Outcome (Hindsight-Fix): gemessen NACH der letzten Bestätigung; σ_72h (D-16) am Ausgangs-Start
    t_out = T + dmax * 3_600_000
    i_out = last_close_idx(times1m, t_out)
    sig_o = sig72_series(price1m, i_out)
    okv = ~np.isnan(sig_o)
    # F-R4b-3 (Runde 4b): EMBARGO AUCH FÜR DEN AUSGANG — das Ausgangsfenster [t_out, t_out+72h]
    # muss komplett in der Selektion liegen. Vorher war nur das BESTÄTIGUNGSFenster (T+72h)
    # embargiert → Ereignisse nahe SEL_END hatten OOS-2025/26-Preise im Ausgang (n_outcome_censored=0).
    # Jetzt: betroffene Ereignisse = zensiert gezählt (okv=False).
    okv &= (t_out + H_72B * 60_000) <= SEL_END
    outcome = np.zeros(n_ev, dtype=bool)
    mxo, mno = window_maxmin_at(price1m, i_out, H_72B)
    p0 = price1m[i_out]
    up = (dirn == 1) & okv
    outcome[up] = (mxo[up] / p0[up] - 1) >= sig_o[up]
    dn = (dirn == -1) & okv
    outcome[dn] = (p0[dn] - mno[dn]) / p0[dn] >= sig_o[dn]
    # F-R4-4 (Runde 4): BASISRATE zu GLEICHEN Zeitpunkten + gleicher σ-Definition (Kontrolle ohne Kaskade):
    # am selben Start (letzte Bestätigung), gleiches σ_72h, GEGENTRICHTUNG bzw. BEIDE Richtungen
    outcome_opp = np.zeros(n_ev, dtype=bool)
    outcome_opp[up] = (p0[up] - mno[up]) / p0[up] >= sig_o[up]
    outcome_opp[dn] = (mxo[dn] / p0[dn] - 1) >= sig_o[dn]
    outcome_either = outcome | outcome_opp
    # F-R4b-1b (Runde 4b): BASISRATE RICHTUNGSGLEICH DIREKT (nicht either/2) — Fenster-Eigenschaft am
    # selben Start (letzte Bestätigung), gleiches σ_72h: P(≥1σ UP) und P(≥1σ DOWN), richtungsunabhängig
    # je Ereignis → Vergleich outcome_up vs. base_up / outcome_down vs. base_down (Runde-4b-Review)
    base_up = (mxo / p0 - 1) >= sig_o
    base_dn = (p0 - mno) / p0 >= sig_o
    # Diagnose: alte Definition (Fenster ab Ereigniszeit)
    sig_T = sig72_series(price1m, i_ev)
    okvT = ~np.isnan(sig_T)
    outcome_from_T = np.zeros(n_ev, dtype=bool)
    mxT, mnT = window_maxmin_at(price1m, i_ev, H_72B)
    p0T = price1m[i_ev]
    upT = (dirn == 1) & okvT
    outcome_from_T[upT] = (mxT[upT] / p0T[upT] - 1) >= sig_T[upT]
    dnT = (dirn == -1) & okvT
    outcome_from_T[dnT] = (p0T[dnT] - mnT[dnT]) / p0T[dnT] >= sig_T[dnT]

    # 15m-Deskriptoren bei T (t−dt: letzte ABGESCHLOSSENE 15m-Kerze)
    ft15 = D["tf_feats"]["15m"]
    C15v = ft15["arr"][:, ft15["posmap"][D["C15"]]]
    D50v = ft15["arr"][:, ft15["posmap"][D["D50_15"]]]
    D100v = ft15["arr"][:, ft15["posmap"][D["D100_15"]]]
    cr = pct_rank(C15v, C15v)
    zone = np.minimum(np.abs(D50v), np.abs(D100v))
    zr = pct_rank(zone, zone)
    p15 = np.clip(np.searchsorted(D["tf_times"]["15m"], T - M2_DT_MS["15m"], side="right") - 1,
                  0, len(C15v) - 1)
    year = iso_years(T)
    return dict(n_ev=n_ev, depth=depth, agreement=agreement, delay=delay, has=has,
                whip=whip_tot, surv=surv_first, dmax=dmax,
                outcome=outcome, outcome_valid=okv,
                outcome_opp=outcome_opp, outcome_either=outcome_either,
                base_up=base_up, base_dn=base_dn,
                outcome_from_T=outcome_from_T, outcome_from_T_valid=okvT,
                fan_cr=cr[p15], zone_zr=zr[p15], year=year)

def phase_a_real(D):
    out = {}
    for trig in TRIG_TFS:
        ev_t, ev_d = [], []
        for a, b in PAIRS:
            t_close, dirn_f = real_events(D, trig, f"{a}_{b}")
            ev_t.append(t_close); ev_d.append(dirn_f)
        if not ev_t:
            out[trig] = {"n_events": 0}
            continue
        T_all = np.concatenate(ev_t); dirn_all = np.concatenate(ev_d)
        n_total = int(len(T_all))
        # Embargo: komplettes 72h-Fenster innerhalb der Selektion (OOS unangetastet, D-21)
        m = (T_all >= SEL_START) & (T_all < SEL_END_EV)
        T = T_all[m]; dirn = dirn_all[m]
        if len(T) == 0:
            out[trig] = {"n_events": 0}
            continue
        order = np.argsort(T, kind="stable")
        T = T[order]; dirn = dirn[order]
        st_ = _event_stats(D, T, dirn, trig)
        if st_ is None:
            out[trig] = {"n_events": 0}
            continue
        dep = st_["depth"]; agr = st_["agreement"]
        outcome = st_["outcome"]; ov = st_["outcome_valid"]
        ofT = st_["outcome_from_T"]; ovT = st_["outcome_from_T_valid"]
        year = st_["year"]
        # D-R3-1: Episoden = HAUPT-Stichprobe (bestehende Regel, nicht neu zugeschnitten).
        # Repräsentant = erstes Ereignis des Laufs. Roh-Events = nur für Real-vs-Null-Vergleich.
        starts = episode_starts(T, dirn, W_DEDUP_MS)
        ep = np.zeros(len(T), dtype=bool); ep[starts] = True

        o_either = st_["outcome_either"]
        bu_all, bd_all = st_["base_up"], st_["base_dn"]
        up_all, dn_all = (dirn == 1), (dirn == -1)
        def _block(sel):
            n = int(sel.sum())
            if n == 0:
                return {}
            d_ = dep[sel]; a_ = agr[sel]; o_ = outcome[sel]; o_v_ = ov[sel]
            oe_ = o_either[sel]
            bu_ = bu_all[sel]; bd_ = bd_all[sel]
            up_s = up_all[sel]; dn_s = dn_all[sel]
            ft_ = ofT[sel]; ft_v_ = ovT[sel]
            return {
                "has_1d_share": round(float(st_["has"][sel, -1].mean()), 4),
                "depth_ge4_share": round(float((d_ >= 4).mean()), 4),
                "depth_med": round(float(np.median(d_)), 2),
                "depth_hist_0to7": [int(x) for x in np.bincount(d_, minlength=8)],
                "agreement_ge3_share": round(float((a_ >= 3).mean()), 4),
                "agreement_p95": round(float(np.percentile(a_, 95)), 2),
                "agreement_hist_0to7": [int(x) for x in np.bincount(a_, minlength=8)],
                "delay_h_med_per_scale": {tf: (round(float(np.nanmedian(st_["delay"][sel, j])), 2)
                                               if not np.all(np.isnan(st_["delay"][sel, j])) else None)
                                           for j, tf in enumerate(CONF_TFS)},
                "delay_h_censored_at_72h": True,
                "whipsaw_6h_p50": round(float(np.median(st_["whip"][sel])), 2),
                "whipsaw_6h_p95": round(float(np.percentile(st_["whip"][sel], 95)), 2),
                "survival_h_med": round(float(np.median(st_["surv"][sel])), 2),
                "conf_delay_h_med": round(float(np.median(st_["dmax"][sel])), 2),
                "n_outcome_valid": int(o_v_.sum()),
                "n_outcome_censored": int(n - o_v_.sum()),
                "outcome_k1_72h_after_conf_share": round(float(o_[o_v_].mean()), 4) if o_v_.any() else None,
                "outcome_k1_72h_from_T_diag": round(float(ft_[ft_v_].mean()), 4) if ft_v_.any() else None,
                "outcome_by_depth": {
                    "_note": ("F-R4-4 (Runde 4): VERZERRT — der Fensterstart hängt von der Tiefe ab "
                              "(tiefere Kaskaden = spätere Bestätigung = anderes Ausgangsmoment). "
                              "Deskriptiv, kein Befund (Tiefen-Vergleich nicht auf unterschiedlichem Start)."),
                    "depth_0": round(float(o_[(d_ == 0) & o_v_].mean()), 4) if ((d_ == 0) & o_v_).sum() else None,
                    "depth_1to3": round(float(o_[(d_ >= 1) & (d_ <= 3) & o_v_].mean()), 4)
                                  if ((d_ >= 1) & (d_ <= 3) & o_v_).sum() else None,
                    "depth_4to7": round(float(o_[(d_ >= 4) & o_v_].mean()), 4) if ((d_ >= 4) & o_v_).sum() else None,
                },
                "base_rate_same_time_either_share": round(float(oe_[o_v_].mean()), 4) if o_v_.any() else None,
                # F-R4b-1b (Runde 4b): BASISRATE RICHTUNGSGLEICH DIREKT (nicht either/2) + Outcome je Richtung:
                # outcome_up = Kaskade-up-Events, P(≥1σ_72h UP); base_up = GLEICHE Zeitpunkte (alle Events), P(≥1σ UP)
                "base_rate_same_time_up_share": round(float(bu_[o_v_].mean()), 4) if o_v_.any() else None,
                "base_rate_same_time_down_share": round(float(bd_[o_v_].mean()), 4) if o_v_.any() else None,
                "outcome_up_share": round(float(o_[up_s & o_v_].mean()), 4) if (up_s & o_v_).any() else None,
                "outcome_down_share": round(float(o_[dn_s & o_v_].mean()), 4) if (dn_s & o_v_).any() else None,
                "outcome_vs_base_rate_note": ("F-R4b-1b (Runde 4b): BASISRATE RICHTUNGSGLEICH DIREKT (vorher either/2): "
                    "base_up/down = P(≥1σ_72h UP/DOWN) am GLEICHEN Fensterstart (letzte Bestätigung) + gleicher "
                    "σ-Definition; outcome_up/down = Outcome je Kaskadenrichtung. Direkter Vergleich: outcome_up vs. "
                    "base_up, outcome_down vs. base_down (Runde-4b-Review). Referenz M3-1b (unbedingt, alle "
                    "Zeitpunkte): up 26,6 % / down 24,5 % → Outcome 18 % liegt DARUNTER = offener Hinweis auf "
                    "nachlaufende Bestätigung, aber NOCH KEIN ERGEBNIS (Runde-4-Review, bleibt vorsichtig)."),
                "fan_c15m_p50": round(float(np.median(st_["fan_cr"][sel])), 3),
                "zone_15m_p50": round(float(np.median(st_["zone_zr"][sel])), 3),
            }

        by_year = {}
        for y in sorted(set(year.tolist())):
            epy = (year == y) & ep
            if not epy.any():
                continue
            ovy = ov[epy]
            by_year[int(y)] = {
                "n_episodes": int(epy.sum()),
                "n_events_raw": int((year == y).sum()),
                "depth_ge4_share": round(float((dep[epy] >= 4).mean()), 4),
                "agreement_ge3_share": round(float((agr[epy] >= 3).mean()), 4),
                "outcome_share": round(float(outcome[epy][ovy].mean()), 4) if ovy.sum() else None,
            }
        main_block = _block(ep)
        raw_block = _block(np.ones(len(T), dtype=bool))
        out[trig] = {
            "n_events_raw": int(len(T)),
            "n_episodes": int(ep.sum()),
            "n_events_total": n_total,
            "embargo_note": ("Embargo gilt für BEIDE Fenster (F-R4b-3, Runde 4b): (a) Ereignisse mit "
                "T+72h > SEL_END ausgeschlossen (Bestätigungsfenster komplett in Selektion); "
                "(b) Ereignisse mit t_out+72h > SEL_END (t_out = letzte Bestätigung) haben den "
                "AUSGANG zensiert (n_outcome_censored) — vorher fehlte (b), Ereignisse nahe SEL_END "
                "nutzten OOS-2025/26-Preise im Ausgang. Jetzt: OOS unangetastet, auch im Outcome"),
            "dedup_rule": "KAUSAL (D-R3-1): ein Ereignis ist ein Start, wenn in der Stunde davor kein Ereignis "
                          "gleicher Richtung lag (reine Vergangenheitsprüfung, keine Zukunft); Repräsentant = erstes "
                          "Ereignis. Dieselbe Regel läuft im Null (null_kaskade + Bootstrap + GARCH) identisch. "
                          "1m-POPULATION: 3 Paare kreuzen so dicht, dass Ketten fast nie abreißen (673.286 roh → "
                          "5.412 Episoden) — 1m-Episoden = faktisch Starts nach >=1 ruhiger Stunde (Ausbrüche aus "
                          "ruhigen Phasen), eine andere Population als 'alle Ereignisse'; Real-vs-Null bleibt gültig "
                          "(identisches Zählen), die Interpretation ändert sich",
            "saturation_note": ("F-R4-5 (Runde 4): SÄTTIGUNG — keine Episode mit Tiefe 0/1 (alle ≥ 2 = 30m); "
                                "Agreement ≥ 3 in 99,8 % (über 72h/3 Paare folgt fast immer eine gleichgerichtete "
                                "Kreuzung). Die Bestätigung zählt NUR nachträgliche gleichgerichtete Kreuzungen auf "
                                "gröberen TFs ('grobe Intervalle DREHEN NACH') und ignoriert den bereits "
                                "AUSGERICHTETEN Zustand (dort kommt keine Kreuzung mehr → zählt als weniger "
                                "bestätigt). Das Nutzer-Bild enthält beides → die Kennzahl trennt real vs. Null "
                                "kaum (Tiefen-Histogramme fast identisch, z. B. Tiefe 3: 23,0/23,8/22,1 %) → "
                                "'kein Unterschied' heißt: mit gesättigter Kennzahl NICHT DETEKTIERT, nicht "
                                "'als mechanisch bewiesen'. C/D braucht die Ausrichtung selbst als Zustandsmerkmal "
                                "(Δ-Vorzeichen je Intervall)."),
            **main_block,
            "by_year": by_year,
            "raw_events": {
                "_note": "Roh-Event-Statistik — NUR für den Real-vs-Null-Vergleich (Null zählt identisch roh); "
                         "nicht die Haupt-Stichprobe (s. D-R3-1)",
                "n": int(len(T)),
                "depth_ge4_share": raw_block.get("depth_ge4_share"),
                "depth_med": raw_block.get("depth_med"),
                "depth_hist_0to7": raw_block.get("depth_hist_0to7"),
                "agreement_ge3_share": raw_block.get("agreement_ge3_share"),
                "agreement_p95": raw_block.get("agreement_p95"),
                "agreement_hist_0to7": raw_block.get("agreement_hist_0to7"),
                "outcome_k1_72h_after_conf_share": raw_block.get("outcome_k1_72h_after_conf_share"),
                "outcome_k1_72h_from_T_diag": raw_block.get("outcome_k1_72h_from_T_diag"),
                "has_1d_share": raw_block.get("has_1d_share"),
                "base_rate_same_time_either_share": raw_block.get("base_rate_same_time_either_share"),
                "base_rate_same_time_up_share": raw_block.get("base_rate_same_time_up_share"),
                "base_rate_same_time_down_share": raw_block.get("base_rate_same_time_down_share"),
                "outcome_up_share": raw_block.get("outcome_up_share"),
                "outcome_down_share": raw_block.get("outcome_down_share"),
            },
        }
    return out

# ---------------------------------------------------------------- Null (M2-identische Konstruktion)
def null_kaskade(price, times1m):
    """Kaskaden-Pipeline auf einem 1m-Pfad — EXAKT derselbe Konstruktionsweg wie die reale
    (P1/P2-Fix): resample_completed + rückwärts sma + NaN-bewusste Sign-Flips, Zeitstempel = Open + dt.
    depth = gröbste bestätigte Stufe (P3-Fix). Ohne Outcome (Null-Ziel = Kaskaden-Struktur)."""
    tfs = list(dict.fromkeys(TRIG_TFS + CONF_TFS))
    cache = build_ma_cache(times1m, price, tfs)
    H_ms = W_CONF_MS
    n_conf = len(CONF_TFS)
    conf_events = {}
    for tf in CONF_TFS:
        for a, b in PAIRS:
            d, tc = delta_series(cache, tf, (a, b))
            ch, dirn_f = sign_flips(d)
            conf_events[(tf, f"{a}_{b}")] = (tc[ch], dirn_f)
    res = {}
    for trig in TRIG_TFS:
        ev_t, ev_d = [], []
        for a, b in PAIRS:
            d, tc = delta_series(cache, trig, (a, b))
            ch, dirn_f = sign_flips(d)
            ev_t.append(tc[ch]); ev_d.append(dirn_f)
        T = np.concatenate(ev_t); dirn = np.concatenate(ev_d)
        m = (T >= SEL_START) & (T < SEL_END_EV)
        T = T[m]; dirn = dirn[m]
        order = np.argsort(T, kind="stable")
        T = T[order]; dirn = dirn[order]
        has = np.zeros((len(T), n_conf), dtype=bool)
        for j, tf in enumerate(CONF_TFS):
            for a, b in PAIRS:
                fl_t, fl_d = conf_events[(tf, f"{a}_{b}")]
                for d_ in (1, -1):
                    mm = dirn == d_
                    if not mm.any():
                        continue
                    f = fl_t[fl_d == d_]
                    Tm = T[mm]
                    i0 = np.searchsorted(f, Tm, side="left")
                    ok = i0 < len(f)
                    if not ok.any():
                        continue
                    tfirst = f[i0[ok]]
                    good = tfirst <= Tm[ok] + H_ms
                    if good.any():
                        idxm = np.where(mm)[0][ok][good]
                        has[idxm, j] = True
        depth = depth_from_has(has)
        agreement = has.sum(axis=1)
        # D-R3-1: dieselbe Episoden-Regel wie im Real (gleiche Richtung, <=1h = 1 Episode;
        # Repräsentant = erstes Ereignis) — sonst Äpfel mit Birnen (Haupt = Episoden beidseits).
        starts = episode_starts(T, dirn, W_DEDUP_MS)
        ep = np.zeros(len(T), dtype=bool); ep[starts] = True
        res[trig] = {
            "n_ev": int(len(T)), "n_ep": int(ep.sum()),
            "depth": depth, "agreement": agreement, "has_1d": has[:, -1],
            "ep_depth": depth[ep], "ep_agreement": agreement[ep], "ep_has_1d": has[ep, -1],
        }
    return res

def _in_sample_path(D):
    """In-Sample-1m-Pfad (Datenstart → letzte Bar < SEL_END; OOS 2025/26 unangetastet, D-21).
    Die Vor-2018-Returns dienen dem MA-Warmup der Null (MA200 je TF = 200 Kerzen): so ist die
    Null-Warmup symmetrisch zur realen M2-Datei (Datenstart 2017-08-17, Warmup dort erledigt) —
    statt die ersten ~199 Kerzen je TF der Selektion zu verlieren (1d: ~7 Monate, sonst keine
    1d-Bestätigung bis 2018-09). Ereignisse zählen weiter NUR in [SEL_START, SEL_END_EV)."""
    times1m, price1m = D["times1m"], D["price1m"]
    e = int(np.searchsorted(times1m, SEL_END, side="left")) - 1   # letzte Bar < SEL_END
    t = times1m[:e + 1]
    rets = np.diff(price1m[:e + 1]) / price1m[:e]
    return t, rets

def _qdist(shares):
    """Quantile einer pro-Pfad-Verteilung (Null-VERTEILUNG der Kennzahl) — Basis für die
    Perzentile des realen Werts in der Null-Verteilung (Nutzer-Request Runde 3)."""
    sh = [s for s in shares if s is not None]
    if not sh:
        return None
    a = np.asarray(sh)
    return {"n_paths": int(len(a)),
            "p10": round(float(np.percentile(a, 10)), 4), "p25": round(float(np.percentile(a, 25)), 4),
            "p50": round(float(np.percentile(a, 50)), 4), "p75": round(float(np.percentile(a, 75)), 4),
            "p90": round(float(np.percentile(a, 90)), 4)}

def null_bootstrap(D, n_paths, block, label):
    """Block-Bootstrap (D-37a) — OOS-Fix: Blöcke nur aus In-Sample-Returns (Datenstart → 2024-12;
    die 2017er-Returns = Warmup-Vorlauf, symmetrisch zur realen M2-Datei; OOS 2025/26 unangetastet).
    Blocklänge 2 d = 2.880 1m-Bars; zuverlässig bis ~6h-Skala (12h/1d = weniger unabhängige
    Blöcke → GARCH-Null D-37b trägt die groben Skalen; Spreizung = Null-Sensitivität)."""
    t_sel, rets = _in_sample_path(D)
    n = len(rets)
    if n < 2 * block:
        raise RuntimeError(f"Selektionsperiode ({n} Bars) zu kurz für Block {block}")
    n_positions = (n - block) // block + 1     # Startpositionen 0 … n−block (Block muss hineinpassen)
    n_blocks = (n + block - 1) // block        # genug Blöcke, um n Returns zu decken
    agg = {trig: {"depth": [], "agreement": [], "n_ev": 0, "has_1d": [],
                  "ep_depth": [], "ep_agreement": [], "ep_has_1d": [], "n_ep": 0,
                  "ep_shares": [], "raw_shares": []} for trig in TRIG_TFS}
    t0 = time.time()
    for p in range(n_paths):
        rng = np.random.default_rng(SEED + 1000 + p)
        blks = rng.integers(0, n_positions, n_blocks) * block
        sample = np.concatenate([rets[bl:bl + block] for bl in blks])[:n]
        price = np.concatenate([[1.0], np.exp(np.cumsum(sample))])
        res = null_kaskade(price, t_sel)
        for trig in TRIG_TFS:
            r = res[trig]
            agg[trig]["depth"].append(r["depth"])
            agg[trig]["agreement"].append(r["agreement"])
            agg[trig]["has_1d"].append(r["has_1d"])
            agg[trig]["ep_depth"].append(r["ep_depth"])
            agg[trig]["ep_agreement"].append(r["ep_agreement"])
            agg[trig]["ep_has_1d"].append(r["ep_has_1d"])
            agg[trig]["n_ev"] += r["n_ev"]
            agg[trig]["n_ep"] += r["n_ep"]
            # pro-Pfad-Anteil (Null-VERTEILUNG der Kennzahl — für die Perzentile des realen Werts)
            agg[trig]["ep_shares"].append(round(float((r["ep_depth"] >= 4).mean()), 6) if len(r["ep_depth"]) else None)
            agg[trig]["raw_shares"].append(round(float((r["depth"] >= 4).mean()), 6) if len(r["depth"]) else None)
        if (p + 1) % 50 == 0:
            print(f"  [{label}] {p+1}/{n_paths} Pfade ({time.time()-t0:.0f}s)", flush=True)
    out = {"block_bars": int(block), "n_blocks_drawn_per_path": int(n_blocks),
           "n_block_positions": int(n_positions), "n_paths": int(n_paths),
           "return_pool": "In-Sample-Returns Datenstart (2017-08) → 2024-12 (2017er = Warmup-Vorlauf, symmetrisch zur M2-Datei; OOS 2025/26 unangetastet, D-21)"}
    for trig in TRIG_TFS:
        dep = np.concatenate(agg[trig]["depth"])
        agr = np.concatenate(agg[trig]["agreement"])
        h1d = np.concatenate(agg[trig]["has_1d"]) if agg[trig]["has_1d"] else np.array([], dtype=bool)
        edep = np.concatenate(agg[trig]["ep_depth"]) if agg[trig]["ep_depth"] else np.array([], dtype=int)
        eagr = np.concatenate(agg[trig]["ep_agreement"]) if agg[trig]["ep_agreement"] else np.array([], dtype=int)
        eh1d = np.concatenate(agg[trig]["ep_has_1d"]) if agg[trig]["ep_has_1d"] else np.array([], dtype=bool)
        # D-R3-1: HAUPT = Episoden (gleiche Regel wie im Real); raw_events = Roh-Vergleich
        out[trig] = {
            "n_events_raw": int(agg[trig]["n_ev"]),
            "n_episodes": int(agg[trig]["n_ep"]),
            "episodes_per_path": round(agg[trig]["n_ep"] / n_paths, 1),
            "raw_events_per_path": round(agg[trig]["n_ev"] / n_paths, 1),
            "dedup_rule": "KAUSAL (D-R3-1): Start = in der Stunde davor kein Ereignis gleicher Richtung; im Null identisch wie im Real",
            "depth_med": round(float(np.median(edep)), 2) if len(edep) else None,
            "depth_p95": round(float(np.percentile(edep, 95)), 2) if len(edep) else None,
            "depth_ge4_share": round(float((edep >= 4).mean()), 4) if len(edep) else None,
            "depth_hist_0to7": [int(x) for x in np.bincount(edep, minlength=8)] if len(edep) else None,
            "agreement_p50": round(float(np.percentile(eagr, 50)), 2) if len(eagr) else None,
            "agreement_p95": round(float(np.percentile(eagr, 95)), 2) if len(eagr) else None,
            "agreement_ge3_share": round(float((eagr >= 3).mean()), 4) if len(eagr) else None,
            "agreement_hist_0to7": [int(x) for x in np.bincount(eagr, minlength=8)] if len(eagr) else None,
            "has_1d_share": round(float(eh1d.mean()), 4) if len(eh1d) else None,
            "ep_depth_ge4_share_dist": _qdist(agg[trig]["ep_shares"]),
            "ep_shares_sorted": sorted(s for s in agg[trig]["ep_shares"] if s is not None),
            "raw_events": {
                "_note": "Roh-Event-Statistik — NUR für den Real-vs-Null-Vergleich (real zählt identisch roh); nicht die Haupt-Stichprobe (D-R3-1)",
                "n_ev_total": int(agg[trig]["n_ev"]),
                "depth_med": round(float(np.median(dep)), 2),
                "depth_p95": round(float(np.percentile(dep, 95)), 2),
                "depth_ge4_share": round(float((dep >= 4).mean()), 4),
                "agreement_p50": round(float(np.percentile(agr, 50)), 2),
                "agreement_p95": round(float(np.percentile(agr, 95)), 2),
                "agreement_ge3_share": round(float((agr >= 3).mean()), 4),
                "has_1d_share": round(float(h1d.mean()), 4) if len(h1d) else None,
                "depth_ge4_share_dist": _qdist(agg[trig]["raw_shares"]),
            },
        }
    out["elapsed_s"] = round(time.time() - t0, 1)
    return out

def null_garch(D, n_paths):
    """GARCH(1,1)-Pfade (D-37b; Vol-Clustering = registrierte Klasse; trägt 12h/1d).
    Fit: Selektionsmitte, letzte 100k Returns. Pfade auf dem In-Sample-1m-Gitter
    (Datenstart → 2024-12; Warmup-Vorlauf wie Bootstrap; OOS unangetastet)."""
    times1m, price1m = D["times1m"], D["price1m"]
    t_sel, rets = _in_sample_path(D)
    n = len(rets)
    i0 = int(np.searchsorted(times1m, SEL_START + (SEL_END - SEL_START) // 2))
    rets_all = np.diff(price1m) / price1m[:-1]
    rfit = rets_all[max(0, i0 - GARCH_FIT_N):i0]
    w, a, b = fit_garch11(rfit, max_iter=200)
    print(f"  GARCH(1,1) Fit: ω={w:.3e} α={a:.4f} β={b:.4f} (α+β={a+b:.3f})", flush=True)
    agg = {trig: {"depth": [], "agreement": [], "n_ev": 0, "has_1d": [],
                  "ep_depth": [], "ep_agreement": [], "ep_has_1d": [], "n_ep": 0,
                  "ep_shares": [], "raw_shares": []} for trig in TRIG_TFS}
    t0 = time.time()
    for p in range(n_paths):
        rng = np.random.default_rng(SEED + 5000 + p)
        r = sim_garch11(n, w, a, b, rng)
        price = np.concatenate([[1.0], np.exp(np.cumsum(r))])
        res = null_kaskade(price, t_sel)
        for trig in TRIG_TFS:
            rr = res[trig]
            agg[trig]["depth"].append(rr["depth"])
            agg[trig]["agreement"].append(rr["agreement"])
            agg[trig]["has_1d"].append(rr["has_1d"])
            agg[trig]["ep_depth"].append(rr["ep_depth"])
            agg[trig]["ep_agreement"].append(rr["ep_agreement"])
            agg[trig]["ep_has_1d"].append(rr["ep_has_1d"])
            agg[trig]["n_ev"] += rr["n_ev"]
            agg[trig]["n_ep"] += rr["n_ep"]
            agg[trig]["ep_shares"].append(round(float((rr["ep_depth"] >= 4).mean()), 6) if len(rr["ep_depth"]) else None)
            agg[trig]["raw_shares"].append(round(float((rr["depth"] >= 4).mean()), 6) if len(rr["depth"]) else None)
        if (p + 1) % 20 == 0:
            print(f"  [garch] {p+1}/{n_paths} Pfade ({time.time()-t0:.0f}s)", flush=True)
    out = {"vol_class": "GARCH(1,1), Gaussian-Innovation (registrierte Vol-Klasse, D-37b)",
           "params": {"w": w, "a": a, "b": b}, "n_paths": int(n_paths),
           "fit_pool": "Selektionsmitte, 100k aufeinanderfolgende Returns",
           "path_grid": "In-Sample-1m-Gitter Datenstart → 2024-12 (D-21: OOS unangetastet)"}
    for trig in TRIG_TFS:
        dep = np.concatenate(agg[trig]["depth"])
        agr = np.concatenate(agg[trig]["agreement"])
        h1d = np.concatenate(agg[trig]["has_1d"])
        edep = np.concatenate(agg[trig]["ep_depth"]) if agg[trig]["ep_depth"] else np.array([], dtype=int)
        eagr = np.concatenate(agg[trig]["ep_agreement"]) if agg[trig]["ep_agreement"] else np.array([], dtype=int)
        eh1d = np.concatenate(agg[trig]["ep_has_1d"]) if agg[trig]["ep_has_1d"] else np.array([], dtype=bool)
        # D-R3-1: HAUPT = Episoden (gleiche Regel wie im Real); raw_events = Roh-Vergleich
        out[trig] = {
            "n_events_raw": int(agg[trig]["n_ev"]),
            "n_episodes": int(agg[trig]["n_ep"]),
            "episodes_per_path": round(agg[trig]["n_ep"] / n_paths, 1),
            "raw_events_per_path": round(agg[trig]["n_ev"] / n_paths, 1),
            "dedup_rule": "KAUSAL (D-R3-1): Start = in der Stunde davor kein Ereignis gleicher Richtung; im Null identisch wie im Real",
            "depth_med": round(float(np.median(edep)), 2) if len(edep) else None,
            "depth_p95": round(float(np.percentile(edep, 95)), 2) if len(edep) else None,
            "depth_ge4_share": round(float((edep >= 4).mean()), 4) if len(edep) else None,
            "depth_hist_0to7": [int(x) for x in np.bincount(edep, minlength=8)] if len(edep) else None,
            "agreement_p50": round(float(np.percentile(eagr, 50)), 2) if len(eagr) else None,
            "agreement_p95": round(float(np.percentile(eagr, 95)), 2) if len(eagr) else None,
            "agreement_ge3_share": round(float((eagr >= 3).mean()), 4) if len(eagr) else None,
            "agreement_hist_0to7": [int(x) for x in np.bincount(eagr, minlength=8)] if len(eagr) else None,
            "has_1d_share": round(float(eh1d.mean()), 4) if len(eh1d) else None,
            "ep_depth_ge4_share_dist": _qdist(agg[trig]["ep_shares"]),
            "ep_shares_sorted": sorted(s for s in agg[trig]["ep_shares"] if s is not None),
            "raw_events": {
                "_note": "Roh-Event-Statistik — NUR für den Real-vs-Null-Vergleich (real zählt identisch roh); nicht die Haupt-Stichprobe (D-R3-1)",
                "n_ev_total": int(agg[trig]["n_ev"]),
                "depth_med": round(float(np.median(dep)), 2), "depth_p95": round(float(np.percentile(dep, 95)), 2),
                "depth_ge4_share": round(float((dep >= 4).mean()), 4),
                "agreement_p50": round(float(np.percentile(agr, 50)), 2),
                "agreement_p95": round(float(np.percentile(agr, 95)), 2),
                "agreement_ge3_share": round(float((agr >= 3).mean()), 4),
                "has_1d_share": round(float(h1d.mean()), 4),
                "depth_ge4_share_dist": _qdist(agg[trig]["raw_shares"]),
            },
        }
    out["elapsed_s"] = round(time.time() - t0, 1)
    return out

def power_check_1d(D, n_paths):
    """1d-Bestätigungs-Statistik (Anteil 1m-Events mit ≥1 gleichgerichteter 1d-Kreuzung ≤72h)
    bei Blocklängen 2 d / 100 d / 200 d (In-Sample-Returns, Warmup-Vorlauf, OOS-Fix).
    F-R4b-1 (Runde 4b): DEFINITION = „mindestens ein Paar" (wie Real/Bootstrap/GARCH) und der
    2-d-Punkt liegt IN DIESER Funktion → nur die Blocklänge variiert. M2-identische Konstruktion."""
    t_sel, rets = _in_sample_path(D)
    n = len(rets)
    out = {}
    for L in POWER_BLOCKS:
        n_positions = (n - L) // L + 1      # Startpositionen 0 … n−L
        nbl = (n + L - 1) // L              # genug Blöcke für n Returns
        shares = []
        t0 = time.time()
        for p in range(n_paths):
            rng = np.random.default_rng(SEED + 9000 + p * 7)
            blks = rng.integers(0, n_positions, nbl) * L
            sample = np.concatenate([rets[bl:bl + L] for bl in blks])[:n]
            price = np.concatenate([[1.0], np.exp(np.cumsum(sample))])
            cache = build_ma_cache(t_sel, price, ["1m", "1d"])
            ev_t, ev_d = [], []
            for a, b in PAIRS:
                d, tc = delta_series(cache, "1m", (a, b))
                ch, dirn_f = sign_flips(d)
                ev_t.append(tc[ch]); ev_d.append(dirn_f)
            T = np.concatenate(ev_t); dirn = np.concatenate(ev_d)
            m = (T >= SEL_START) & (T < SEL_END_EV)
            T = T[m]; dirn = dirn[m]
            # F-R4b-1 (Runde 4b): Definition = „mindestens ein Paar bestätigt" (Boolean je Ereignis),
            # IDENTISCH wie Real (has[:, -1]) + null_bootstrap/GARCH. Vorher: Summe der Paare /
            # Ereignisse = Mittel der bestätigten Paare je Ereignis → NICHT mit Real vergleichbar.
            hit_ev = np.zeros(len(T), dtype=bool)
            for d_ in (1, -1):
                mm = dirn == d_
                if not mm.any():
                    continue
                Tm = T[mm]
                idxm = np.where(mm)[0]
                for a, b in PAIRS:
                    d1, t1 = delta_series(cache, "1d", (a, b))
                    ch, dirn_f = sign_flips(d1)
                    fl = t1[ch][dirn_f == d_]
                    i0 = np.searchsorted(fl, Tm, side="left")
                    ok = i0 < len(fl)
                    if ok.any():
                        good = fl[i0[ok]] <= Tm[ok] + W_CONF_MS
                        if good.any():
                            hit_ev[idxm[ok][good]] = True
            shares.append(hit_ev.sum() / max(len(T), 1))
            if (p + 1) % 20 == 0:
                print(f"  [power L={L}] {p+1}/{n_paths} ({time.time()-t0:.0f}s)", flush=True)
        shares = np.array(shares)
        out[f"blocks_{nbl}"] = {
            "L_bars": int(L), "n_blocks": int(nbl), "n_paths": int(n_paths),
            "has_1d_p50": round(float(np.median(shares)), 4),
            "has_1d_p75": round(float(np.percentile(shares, 75)), 4),
            "has_1d_p90": round(float(np.percentile(shares, 90)), 4),
            "spread_p90_minus_p50": round(float(np.percentile(shares, 90) - np.median(shares)), 4),
        }
    return out

# NOTE (D-R3-2): τ-Gruppen-Korrelation ENTFERNT (Nutzer-Review 2026-11-13).
# 4 Invaliditäten: (1) Tautologie (gleiche τ = gleicher Filter, Korrelation per Konstruktion),
# (2) kein Null-/Kontrollvergleich, (3) MA-Niveaus statt Änderungen (Trend-Artefakt),
# (4) unterschiedliches Gitter/Stride (pre-P8). Redundanz bereits arithmetisch belegt
# (24/63 Zellen gleiche Fensterlänge, WP-005 §3.1). Falls später gewünscht: d-/v-Features
# auf gemeinsamen Zeitpunkten + Kontrollgruppe aus Zellen mit UNTERSCHIEDLICHER Fensterlänge.

# ---------------------------------------------------------------- Pipeline-Konsistenz (P2-Pflichttest)
def pipeline_consistency(D):
    """Pflicht-Test (Claude-Review P2): die Null-Konstruktion (1m → resample_completed + sma +
    Sign-Flips) auf dem ECHTEN Kurs muss die realen Ereignisse (M2-Produkt) reproduzieren —
    sonst misst die Null nicht die mechanische Fortpflanzung. Vergleich je Trigger-TF:
    (t_close, dirn)-Paare in [SEL_START, SEL_END_EV).
    Erwartete Restabweichungen: float32-Rundung der M2-Dateien (Δ≈0) und die 1d-WARMUP-Kante
    (M2-Datei startet 2018-03-10; 1m/5m-Kanten liegen vor der Selektion)."""
    times1m, price1m = D["times1m"], D["price1m"]
    # In-Sample-Pfad (Datenstart → 2024-12): Warmup-Vorlauf wie bei der realen M2-Datei
    # (sonst verliert die Null-Konstruktion die ersten ~199 Kerzen je TF der Selektion —
    # z. B. 1d: keine Bestätigung bis ~2018-09, real aber ab 2018-03-10)
    t_sel, _ = _in_sample_path(D)
    e = int(np.searchsorted(times1m, SEL_END, side="left")) - 1
    price_sel = price1m[:e + 1]
    out = {}
    ok_all = True
    for trig in TRIG_TFS:
        cache = build_ma_cache(t_sel, price_sel, [trig])
        n_r = n_n = n_match = 0
        per_pair = {}
        for a, b in PAIRS:
            dser, tt = tf_series(D, trig, f"{a}_{b}")
            ch_r, dirn_r = sign_flips(dser)
            T_r = tt[ch_r] + M2_DT_MS[trig]
            mr = (T_r >= SEL_START) & (T_r < SEL_END_EV)
            T_r, dirn_r = T_r[mr], dirn_r[mr]
            d_n, tc_n = delta_series(cache, trig, (a, b))
            ch_n, dirn_n = sign_flips(d_n)
            T_n = tc_n[ch_n]; dirn_n = dirn_n
            mn = (T_n >= SEL_START) & (T_n < SEL_END_EV)
            T_n, dirn_n = T_n[mn], dirn_n[mn]
            or_r = np.lexsort((dirn_r, T_r)); or_n = np.lexsort((dirn_n, T_n))
            T_r, dirn_r = T_r[or_r], dirn_r[or_r]
            T_n, dirn_n = T_n[or_n], dirn_n[or_n]
            nmin = min(len(T_r), len(T_n))
            match = int(np.sum((T_r[:nmin] == T_n[:nmin]) & (dirn_r[:nmin] == dirn_n[:nmin])))
            per_pair[f"{a}_{b}"] = {"n_real": int(len(T_r)), "n_null": int(len(T_n)),
                                    "n_exact_match": match,
                                    "mismatch": int(max(len(T_r), len(T_n)) - match)}
            n_r += len(T_r); n_n += len(T_n); n_match += match
        mismatch = max(n_r, n_n) - n_match
        rate = mismatch / max(1, max(n_r, n_n))
        ok = bool(rate <= 0.01 and abs(n_r - n_n) <= max(3, int(0.01 * n_r)))
        ok_all = ok_all and ok
        out[trig] = {"n_real": int(n_r), "n_null": int(n_n), "n_exact_match": int(n_match),
                     "mismatch": int(mismatch), "mismatch_rate": round(rate, 6), "ok": ok,
                     "per_pair": per_pair}
    out["note"] = ("P2-Pflichttest: Null-Konstruktion auf echtem Kurs vs M2-Produkt (gleicher "
                   "In-Sample-Pfad inkl. 2017er-Warmup). Restabweichungen nur erwartet von "
                   "float32-Rundung (M2-Datei) und der 1d-WARMUP-Dateikante (M2-Datei startet "
                   "2018-03-09/10; Null-Warmup endet 2018-03-03 → ~6 Tage 1d-Erstkante).")
    out["ok"] = bool(ok_all)
    return out

# ---------------------------------------------------------------- Main
def main():
    t_start = time.time()
    print(f"Kaskade A0+A — MODE={MODE}", flush=True)
    ok = self_tests()
    if not ok:
        print("Abbruch: Self-Tests fehlgeschlagen", flush=True)
        sys.exit(1)
    if MODE == "selftests":
        print(json.dumps({"selftests": SELFTESTS}, indent=1))
        return
    D = load_data()
    print(f"Daten geladen: {D['n1m']} 1m-Bars", flush=True)
    print("Phase A0 …", flush=True)
    a0 = phase_a0(D)
    print(f"  TPs: {a0['tp_counts_by_scale']}", flush=True)
    for s in A0_TF_TARGETS:
        pr = a0["pattern_rate_by_scale"][s]
        print(f"  {s}: TP {pr['tp']} | Control {pr.get('control')} | Lift {pr.get('lift')}", flush=True)
    if MODE == "a0only":
        # D-R3-4: billige A0-Iteration (ohne Phase A / Nulls / Power), eigener Report
        report = {
            "meta": {
                "script": "WORKING/TOOLS/kaskade_a0a.py", "mode": MODE, "seed": SEED,
                "selection": "2018-03-01 → 2024-12-31 (OOS unangetastet, D-21)",
                "selftests": SELFTESTS,
                "a0only_note": "a0only-Modus (D-R3-4 Iteration): Phase A / Nulls / Power nicht ausgeführt; "
                               "Vollreport bleibt kaskade_a0a_report.json",
            },
            "phase_a0": a0,
        }
        sha = hashlib.sha256(json.dumps({"phase_a0": a0}, sort_keys=True).encode()).hexdigest()
        report["content_sha256"] = sha
        os.makedirs(OUT, exist_ok=True)
        fp = os.path.join(OUT, "kaskade_a0a_report_a0only.json")
        with open(fp, "w") as f:
            json.dump(report, f, indent=1, ensure_ascii=False)
        print(f"Report (a0only): {fp} (sha {sha[:12]}…)", flush=True)
        return
    print("Phase A (real) — HAUPT = Episoden (D-R3-1) …", flush=True)
    a_real = phase_a_real(D)
    for trig, r in a_real.items():
        print(f"  {trig}: Episoden n={r.get('n_episodes')} (roh {r.get('n_events_raw')}) "
              f"depth≥4 {r.get('depth_ge4_share')} agreement≥3 {r.get('agreement_ge3_share')} "
              f"outcome_after_conf {r.get('outcome_k1_72h_after_conf_share')} "
              f"[roh depth≥4 {r.get('raw_events', {}).get('depth_ge4_share')}]", flush=True)
    print("Pipeline-Konsistenz (P2-Pflichttest) …", flush=True)
    cons = pipeline_consistency(D)
    for trig in TRIG_TFS:
        c = cons[trig]
        print(f"  {trig}: real={c['n_real']} null={c['n_null']} mismatch={c['mismatch']} "
              f"({c['mismatch_rate']:.4%}) ok={c['ok']}", flush=True)
    if not cons["ok"]:
        print("  ⚠ Toleranz überschritten — Details im Report (pipeline_consistency)", flush=True)
    report = {
        "meta": {
            "script": "WORKING/TOOLS/kaskade_a0a.py", "mode": MODE, "seed": SEED,
            "selection": "2018-03-01 → 2024-12-31 (OOS unangetastet, D-21)",
            "start_family_D39": {"pairs": [f"{a}-{b}" for a, b in PAIRS], "trigger_tfs": TRIG_TFS,
                                 "conf_tfs": CONF_TFS, "w_conf_h": W_CONF_H, "w_whip_h": W_WHIP_H},
            "null_D37": {"bootstrap_block_bars": BOOT_BLOCK, "bootstrap_n_paths": N_BOOT,
                         "bootstrap_note": "L = 2 d (D-37a: zuverlässig bis ~6h-Skala; 12h/1d = GARCH-Null)",
                         "garch_class": "GARCH(1,1) Gaussian (registriert)", "garch_n_paths": N_GARCH},
            "selftests": SELFTESTS,
            "notes": [
                "Konvention: alle Zeitstempel = Kerzen-Open + dt (Wissenszeitpunkt; kausal, kein Look-Ahead); "
                "Deskriptoren-Matching auf t−dt (letzte abgeschlossene Kerze)",
                "Real und Null = gleicher Konstruktionsweg: resample_completed + rückwärts sma (M2-identisch), "
                "NaN-bewusste Sign-Flips, Δ = (MA_a − MA_b)/MA200 × 100 (P1/P2-Fix)",
                "Pflicht-Test: pipeline_consistency = Null-Konstruktion auf echtem Kurs vs M2-Produkt (P2-Fix)",
                "Embargo (F-R4b-3, Runde 4b): (a) Ereignisse mit T+72h > SEL_END fallen aus Kaskaden-Statistiken "
                "(Bestätigungsfenster in Selektion); (b) Ausgang zensiert, wenn t_out+72h > SEL_END "
                "(n_outcome_censored) → OOS 2025/26 unangetastet, auch im Outcome (D-21)",
                "Bootstrap-/GARCH-Pool = In-Sample-Returns (Datenstart 2017-08 → 2024-12; 2017er = "
                "Warmup-Vorlauf, symmetrisch zur realen M2-Datei; OOS 2025/26 unangetastet, D-21)",
                "Outcome (≥1σ_72h, D-16) gemessen NACH der letzten Bestätigung (Hindsight-Fix); from_T = Diagnose",
                "A0: TP-Seite und Kontrollseite = identische 24h-Fenster-Statistik endend am Zeitstempel (P7-Fix)",
                "A0: Wendepunkt = Extrem-Index (P6-Fix); Kandidaten sortiert → Ausschlusszone wirkt (P5-Fix); "
                "Fenster = 24 h (P4-Fix)",
                "depth = gröbste bestätigte Stufe (P3-Fix)",
                "HAUPT-Stichprobe (D-R3-1): Episoden — gleiche Richtung, aufeinanderfolgend <=1h = 1 Kaskadenstart, "
                "Repräsentant = erstes Ereignis; dieselbe Regel läuft im Null (Bootstrap + GARCH) identisch. "
                "Roh-Events (phase_a_real.raw_events / null_*.raw_events) = NUR für den Real-vs-Null-Vergleich",
                "A0 = DESKRIPTIVE Analyse, kein gezählter Test (D-R3-3): Muster (cross_1m≥5 & C-Rang oberes Tertile) "
                "wurde nach Datenbekanntheit festgelegt (willkürlich) → Signifikanztest wäre nach der Sicht gebaut. "
                "Checks: absolute Raten je Skala (pattern_rate_by_scale), Triviality der ≥5-Schwelle (triviality_check), "
                "Einheiten TP-/Kontroll-Fenster (units_check). Falls A0 etwas hergibt → gezähltes Feature in Phase D",
                "D-R3-4 (DEFEKT-KORREKTUR, VOR Befund, Record — keine neue Variante): alte A0-Kontrollgruppe = "
                "±12h-Exklusion → 5m-Überlebende ≈2,2 % = ruhigster Markt; Lift 61/3,8/1,1/1,0 trackte exakt den "
                "Überleibenden-Anteil 2,2 %/12,8 %/48 %/95,6 % = Sperrzonen-Artefakt, KEIN Signal. Korrektur: "
                "Sperrzone skalen-eigen (±½ × mediane Lauf-Länge, Floor 1h) + Matching auf |24h-Return| (t-messbar) "
                "+ Balance-Tabelle + verbleibender Zeitanteil je Skala (control_by_scale.*.balance/.excl/.time_share_remaining)",
                "τ-Gruppen-Korrelation: ENTFERNT (D-R3-2, Nutzer-Review 2026-11-13; 4 Invaliditäten; Redundanz "
                "bereits arithmetisch belegt: 24/63 Zellen gleiche Fensterlänge, WP-005 §3.1)",
                "Muster (cross_1m≥5 & C-Rang oberes Tertile) = deskriptive Definition, NIE ein Beleg (D-39-Familie)",
                "RUNDE 4 (Nutzer-Review 2026-11-14, Defekt-Korrekturen + Report-Vollständigkeit — KEINE neuen "
                "Varianten): (1) Kaskaden-Kennzahl GESÄTTIGT — keine Episode mit Tiefe 0/1, Agreement ≥ 3 in "
                "99,8 %; zählt nur 'grobe Intervalle drehen nach', ignoriert den bereits ausgerichteten Zustand "
                "→ 'kein Unterschied' = mit gesättigter Kennzahl NICHT DETEKTIERT (siehe saturation_note); "
                "(2) A0 = WEDER HYPOTHESE NOCH GEGENBELEG — nicht weiter ausbauen (siehe phase_a0.note); "
                "(3) NULL-SENSITIVITÄT: Kennzahl hängt am Null-Design (v. a. grobe Skalen) → Sektion "
                "null_sensitivity (GARCH-1m-Episoden +46 %; 1d-Anteil verschiebt sich mit Blocklänge — "
                "Runde 4b: die Aussage 'real ≈2 Spreizungen unter der Lang-Block-Null' ist GEGEBEN, "
                "Definitions-Fehler des Power-Checks, F-R4b-1); (4) OUTCOME-BASISRATE: outcome vs. "
                "base_rate_same_time_either_share (GLEICHE Zeitpunkte + gleiche σ-Definition, beide Richtungen); "
                "by_depth-Vergleich verzerrt (Fensterstart tiefenabhängig) → deskriptiv; "
                "(5) FIXES: tp_per_year Faktor 10 (F-R4-1); C-Rang/σ-Tertile/Zigzag-Std NUR aus Selektion "
                "(F-R4-2, OOS unangetastet, D-21). NEXT: C/D mit Zustandsmerkmalen als Zahlen "
                "(Δ-Vorzeichen je Intervall = Ausrichtung, Fächer, Winkel, 50/100/200-Zonen-Abstand) + "
                "Grundlinie Alter+Volatilität + Basisrate als Pflicht (Nutzer-Gate).",
                "RUNDE 4b (Nutzer-Review 2026-11-14, Defekt-Korrekturen + Präzisierung — KEINE A/A0-Varianten): "
                "(1) POWER-CHECK = GLEICHE DEFINITION wie Real (≥1 Paar bestätigt, Boolean je Ereignis) + 2d-Punkt "
                "in derselben Funktion (nur die Blocklänge variiert) — alte Werte L100d/L200d = 'Mittel der Paare' "
                "= NICHT vergleichbar, F-R4b-1; (2) BASISRATE RICHTUNGSGLEICH DIREKT: "
                "base_rate_same_time_up/down_share + outcome_up/down_share (vorher either/2), F-R4b-1b; "
                "(3) tp_per_year mit Float-Jahren 6.83 statt ganzzahlig 6 → 5m ≈3.786, 1d ≈16.4, F-R4b-2; "
                "(4) EMBARGO AUCH FÜR DEN AUSGANG: t_out+72h ≤ SEL_END, sonst zensiert (n_outcome_censored) → "
                "OOS 2025/26 unangetastet, auch im Outcome, F-R4b-3; (5) A0 ABGESCHLOSSEN — Begründung: "
                "C-Terzil-Balance TP 0.5006 vs. Kontrolle 0.4312 = die Mustertreffer-Raten, Lift 1.161 = ihr "
                "Verhältnis → Matching nicht bei der Mustervariable gegriffen, F-R4b-4; "
                "(6) C/D: Alter = KAUSAL (Zeit seit letzter Gegenkreuzung des Paares bei t; NICHT "
                "Zigzag-Lauflänge = Look-Ahead), F-R4b-5; "
                "(7) WP-007 Makro PARKEN bis C/D-Labels + Grundlinie stehen; CG-±1-Tag-Versatz als offene "
                "Diagnose-Frage; keine Makro-Merkmale ohne Historie ab 2018 + 1-Tag-Lag, F-R4b-6. "
                "NEXT UNVERÄNDERT: C/D (Nutzer-Gate: Zustandsmerkmale als Zahlen, Δ-Vorzeichen je Intervall, "
                "Fächer, Winkel, 50/100/200-Zonen-Abstand; Grundlinie Alter-kausal+Volatilität; Basisrate "
                "richtungsgleich als Pflicht) + D-38-Markierung (NUTZER, nackter Kurs OHNE MAs, 2018–2024) "
                "= wichtigster offener Schritt.",
            ],
        },
        "phase_a0": a0,
        "phase_a_real": a_real,
        "pipeline_consistency": cons,
    }
    print(f"Null-Bootstrap ({N_BOOT} Pfade, Block={BOOT_BLOCK} Bars) …", flush=True)
    nb = null_bootstrap(D, N_BOOT, BOOT_BLOCK, "boot")
    report["null_bootstrap"] = nb
    if N_GARCH > 0:
        print(f"Null-GARCH ({N_GARCH} Pfade) …", flush=True)
        report["null_garch"] = null_garch(D, N_GARCH)
    if POWER_N > 0:
        print(f"Power-Check 1d ({POWER_N} Pfade × 3 Blocklängen 2d/100d/200d, gleiche Definition wie Real) …", flush=True)
        report["power_check_1d"] = power_check_1d(D, POWER_N)
        report["power_check_1d"]["main_null_point"] = {"note": ("F-R4b-1 (Runde 4b): der L = 2 d Punkt liegt JETZT IN "
            "dieser Sektion (gleiche Definition wie Real: ≥1 Paar bestätigt). null_bootstrap (L = 2 d, raw "
            "has_1d_share) oben = gleiche Definition, unabhängiger Konstruktionspfad = Referenz")}
    # Perzentile des realen Werts in den Null-Verteilungen (pro-Pfad-Verteilung, Episoden-Haupt;
    # Nutzer-Request Runde 3: „zuerst die Perzentile des realen Werts in den beiden Null-Verteilungen“)
    def _real_pct(real_val, shares_sorted):
        if not shares_sorted or real_val is None:
            return None
        a = np.asarray(shares_sorted)
        return round(float(np.searchsorted(a, real_val, side="right") / len(a)), 4)
    real_vs_null = {}
    for trig in TRIG_TFS:
        real_val = a_real.get(trig, {}).get("depth_ge4_share")
        b = nb.get(trig, {})
        g = report.get("null_garch", {}).get(trig, {}) if N_GARCH else {}
        real_vs_null[trig] = {
            "note": "Perzentile des REALEN Werts (Episoden depth≥4) in der Null-Verteilung (pro-Pfad-Anteil); "
                    "≈0.5 = Mitte der Null — kein Unterschied; →1 = Real über der Null",
            "real_episode_depth_ge4": real_val,
            "boot": {"p50": (b.get("ep_depth_ge4_share_dist") or {}).get("p50"),
                     "p10": (b.get("ep_depth_ge4_share_dist") or {}).get("p10"),
                     "p90": (b.get("ep_depth_ge4_share_dist") or {}).get("p90"),
                     "real_percentile": _real_pct(real_val, b.get("ep_shares_sorted", []))},
            "garch": ({"p50": (g.get("ep_depth_ge4_share_dist") or {}).get("p50"),
                       "p10": (g.get("ep_depth_ge4_share_dist") or {}).get("p10"),
                       "p90": (g.get("ep_depth_ge4_share_dist") or {}).get("p90"),
                       "real_percentile": _real_pct(real_val, g.get("ep_shares_sorted", []))}
                      if N_GARCH else None),
        }
    report["real_vs_null"] = real_vs_null
    # F-R4-3 (Runde 4, Review): NULL-SENSITIVITÄT als Zahl im Report — „konsistent mit der Mechanik"
    # gilt je Skala nur für die GEWÄHLTE Null; die Kennzahl hängt am Null-Design (v. a. grobe Skalen).
    pw = report.get("power_check_1d", {}) if POWER_N else {}
    # F-R4b-1 (Runde 4b): Power-Block-Points aus den echten Keys (L_bars) statt harter blocks_Namen
    pw_points = {}
    for k, v in sorted(pw.items(), key=lambda kv: kv[1].get("L_bars", 0) if isinstance(kv[1], dict) else 0):
        if isinstance(v, dict) and "L_bars" in v:
            pw_points[f"L{v['L_bars'] // 1440}d_p50"] = v.get("has_1d_p50")
    null_sensitivity = {}
    for trig in TRIG_TFS:
        a = a_real.get(trig, {})
        b = nb.get(trig, {})
        g = report.get("null_garch", {}).get(trig, {}) if N_GARCH else {}
        null_sensitivity[trig] = {
            "note": ("Null-Sensitivität (Runde 4 + Runde 4b): GARCH bildet die Ereignisstruktur "
                     "ungenau ab (1m: Episoden/Pfad ≈ +46 % über dem Real; 5m: ≈ im Bereich des Real "
                     "— siehe Zahlen). "
                     "F-R4b-1 (Runde 4b, DEFEKT-FIX): der Power-Check zählte vorher 'Mittel der "
                     "bestätigten Paare je Ereignis' → NICHT mit Real (≥1 Paar) vergleichbar; die Aussage "
                     "'real liegt ~2 Spreizungen unter der Lang-Block-Null' ist damit UNGÜLTIG (gestrichen). "
                     "Jetzt: GLEICHE Definition wie Real (≥1 Paar, Boolean je Ereignis) und der 2d-Punkt "
                     "liegt in derselben Funktion (POWER_BLOCKS) → variiert NUR die Blocklänge. "
                     "Vergleich: real vs. boot_L2d vs. garch vs. L2d/L100d/L200d unten (gleiche "
                     "Definition); 'konsistent mit der Mechanik' gilt für grobe Skalen nur je nachdem, "
                     "welche Null man nimmt (D-37-Sensitivität)."),
            "episodes_per_path": {"real": a.get("n_episodes"),
                                  "boot": b.get("episodes_per_path"),
                                  "garch": g.get("episodes_per_path") if N_GARCH else None},
            "has_1d_share_raw": {"real": (a.get("raw_events") or {}).get("has_1d_share"),
                                 "boot_L2d": (b.get("raw_events") or {}).get("has_1d_share"),
                                 "garch": (g.get("raw_events") or {}).get("has_1d_share") if N_GARCH else None,
                                 **pw_points},
        }
    report["null_sensitivity"] = null_sensitivity
    report["elapsed_s"] = round(time.time() - t_start, 1)
    def strip_keys(obj, keys):
        if isinstance(obj, dict):
            return {k: strip_keys(v, keys) for k, v in obj.items() if k not in keys}
        if isinstance(obj, list):
            return [strip_keys(v, keys) for v in obj]
        return obj
    content = strip_keys(report, {"elapsed_s"})
    sha = hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()
    report["content_sha256"] = sha
    os.makedirs(OUT, exist_ok=True)
    fp = os.path.join(OUT, "kaskade_a0a_report.json")
    with open(fp, "w") as f:
        json.dump(report, f, indent=1, ensure_ascii=False)
    print(f"Report: {fp} (sha {sha[:12]}…, {report['elapsed_s']} s)", flush=True)
    print("Kernvergleich (real vs. Null) — HAUPT = Episoden (D-R3-1, identische Regel beidseits):", flush=True)
    for trig in TRIG_TFS:
        r = a_real.get(trig, {})
        rv = real_vs_null.get(trig, {})
        print(f"  {trig}: n real={r.get('n_episodes')} boot={nb.get(trig, {}).get('n_episodes')} "
              f"garch={report.get('null_garch', {}).get(trig, {}).get('n_episodes') if N_GARCH else '-'} | "
              f"depth≥4 real={r.get('depth_ge4_share')} boot={nb.get(trig, {}).get('depth_ge4_share')} "
              f"garch={report.get('null_garch', {}).get(trig, {}).get('depth_ge4_share') if N_GARCH else '-'} | "
              f"PERZENTILE real in Null: boot={rv.get('boot', {}).get('real_percentile')} "
              f"garch={rv.get('garch', {}).get('real_percentile') if N_GARCH else '-'} "
              f"(boot p50={rv.get('boot', {}).get('p50')})", flush=True)
        print(f"    roh (NUR Null-Vergleich): n real={r.get('n_events_raw')} "
              f"boot={nb.get(trig, {}).get('raw_events', {}).get('n_ev_total')} "
              f"garch={report.get('null_garch', {}).get(trig, {}).get('raw_events', {}).get('n_ev_total') if N_GARCH else '-'} | "
              f"depth≥4 roh real={r.get('raw_events', {}).get('depth_ge4_share')} "
              f"boot={nb.get(trig, {}).get('raw_events', {}).get('depth_ge4_share')} "
              f"garch={report.get('null_garch', {}).get(trig, {}).get('raw_events', {}).get('depth_ge4_share') if N_GARCH else '-'}",
              flush=True)

if __name__ == "__main__":
    main()
