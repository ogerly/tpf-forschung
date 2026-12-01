#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pick_third_asset.py — D-45a: Selektionsregel für das 3. Asset (mechanisch, vorab registriert).

REGEL (WH-001 v1.15 §4.8 D-45a + WP-020 §3, registriert VOR Ergebnis-Ansicht):
  1. Binance-Spot-USDT-Paare (status=TRADING, heute handelbar → survivorship-sicher
     für den Betrieb; Selection historisch).
  2. Ausschlüsse (mechanisch): Hebel-Token (*UP/*DOWN/*BULL/*BEAR), Stablecoin-/Fiat-Basen
     (Liste unten), PAXG (Gold — eigener D-45-Track, kein Krypto-Asset).
  3. Historie ≥ 5 Jahre (onboardDate ≤ 2021-11-22) UND Selektionsfenster-Abdeckung ≥ 90 %
     (erstes reales 1d-Open ≤ 2018-05-15) — dokumentiert (Refinement, fixiert vor Ergebnis).
  4. Liquiditäts-Floor: Median-1d-Quote-Volumen (letzte 90 Tage) ≥ 10,0 Mio USD.
  5. Wahl = Paar mit der NIEDRIGSTEN medianen rollierenden 90-d-Korrelation zu BTC
     im Selektionsfenster 2018-03-01 → 2024-12-31 (NUR Selektionsdaten, D-21-konform).

v2 (2026-11-22, nach Defekt F4): Rate-Limit-Respekt — Pause nach JEDEM Request,
429/418-Backoff mit Retry-After, onboardDate-Vorfilter (spart 1 Request/Kandidat),
Crash-sicherer Zwischen-Cache (Resume), Fortschritt mit flush=True.
Erste Ausführung (v1) brach nach 2 h 16 min ab: keine Pausen bei Teil-Batches →
Rate-Limit-Schleifen. Dokumentiert: WP-020 §6.

Ausgabe: out/shadow/pick_third_asset_report.json (+SHA) + Top-10-Tabelle.
NUTZER-FREIGABE nötig, bevor das Asset gesammelt/trainiert wird (D-45a).
"""
import hashlib, json, os, time, urllib.request, urllib.error
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
OUT = os.path.join(ROOT, "out", "shadow")
CACHE = os.path.join(OUT, "pick_third_asset_cache.json")
API = "https://api.binance.com/api/v3"
SEL_START, SEL_END = 151_986_240_000, 1_735_600_000_000   # 2018-03-01 / 2024-12-31 (ms)
HIST_5Y = SEL_END - 5 * 365.25 * 86_400_000                # ≤ 2021-11-22 (onboardDate)
COV_CUTOFF = 1_526_368_000_000                             # ≤ 2018-05-15 (≥ 90 % Abdeckung)
VOL_FLOOR_USD = 10_000_000
EXCLUDE_BASES = {"USDC", "TUSD", "FDUSD", "DAI", "USDP", "PAXG", "AEUR", "EURI", "EUR",
                 "GBP", "AUD", "BRL", "TRY", "ARS", "JPY", "RUB", "UAH", "NGN", "RON",
                 "ZAR", "PLN", "BUSD", "USDS", "USD1", "USDE", "SUSD", "XUSD", "BTC"}
LEV_SUFFIX = ("UP", "DOWN", "BULL", "BEAR")
PAUSE_S = 0.30                                             # nach JEDEM Request (Rate-Limit-Respekt)

def http_json(url):
    """GET mit Rate-Limit-Respekt: Pause je Request; 429/418 → Retry-After-Backoff (max 8×)."""
    for attempt in range(8):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "tpf-d45a/2.0"})
            with urllib.request.urlopen(req, timeout=30) as r:
                data = json.loads(r.read().decode())
            time.sleep(PAUSE_S)
            return data
        except urllib.error.HTTPError as e:
            if e.code in (429, 418):
                wait = int(e.headers.get("Retry-After", "60") or 60)
                print(f"  ⚠ Rate-Limit {e.code} — warte {wait}s (Versuch {attempt + 1}/8)", flush=True)
                time.sleep(max(wait, 60))
            elif attempt == 7:
                raise
            else:
                time.sleep(2.0 * (attempt + 1))
        except Exception:
            if attempt == 7:
                raise
            time.sleep(2.0 * (attempt + 1))

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()

def klines_1d(symbol, start_ms=0, end_ms=None, limit=1000):
    end_ms = end_ms or (int(time.time() * 1000) - 86_400_000)
    out, cursor = [], start_ms
    while cursor < end_ms:
        b = http_json(f"{API}/klines?symbol={symbol}&interval=1d&startTime={cursor}"
                      f"&endTime={end_ms}&limit={limit}")
        if not b:
            break
        out += [(int(k[0]), float(k[4]), float(k[7])) for k in b]   # open, close, quoteVol
        cursor = int(b[-1][0]) + 86_400_000
        if len(b) < limit:
            break
    return out

def roll_corr_median(a, b, win=90):
    """Median rollierender 90-d-Korrelation; NaN = paarweise entfernt."""
    m = ~(np.isnan(a) | np.isnan(b))
    a, b = a[m], b[m]
    if len(a) < win + 30:
        return np.nan, len(a)
    cors = [np.corrcoef(a[i:i + win], b[i:i + win])[0, 1]
            for i in range(len(a) - win + 1)]
    cors = np.array(cors)[~np.isnan(cors)]
    return (float(np.median(cors)) if cors.size else np.nan), len(a)

def load_cache():
    if os.path.exists(CACHE):
        return json.load(open(CACHE, encoding="utf-8"))
    return {"first_open": {}, "rows": {}}

def save_cache(c):
    json.dump(c, open(CACHE, "w", encoding="utf-8"))

def main():
    os.makedirs(OUT, exist_ok=True)
    cache = load_cache()
    ex = http_json(f"{API}/exchangeInfo")
    info = {s["symbol"]: s for s in ex["symbols"]}
    pairs = [s["symbol"] for s in ex["symbols"]
             if s["quoteAsset"] == "USDT" and s["status"] == "TRADING"
             and s.get("onboardDate", 0) <= HIST_5Y                 # Vorfilter: spart Requests
             and s["baseAsset"] not in EXCLUDE_BASES
             and not (s["baseAsset"].endswith(LEV_SUFFIX) and len(s["baseAsset"]) > 4)]
    print(f"Kandidaten nach Vorfilter (USDT, onboard ≤ 2021-11-22, Ausschlüsse): {len(pairs)}", flush=True)

    btc = klines_1d("BTCUSDT", SEL_START - 120 * 86_400_000, SEL_END)
    btc_t = np.array([k[0] for k in btc]); btc_c = np.array([k[1] for k in btc])
    btc_pos = {int(t): i for i, t in enumerate(btc_t)}

    # F6-Fix: Nicht-ASCII-Symbole ausschließen (URL-Encoding-Falle) + zählen
    bad = [s for s in pairs if not s.isascii() or not s.isalnum()]
    if bad:
        print(f"  ⚠ {len(bad)} nicht-ASCII/alnum Symbole übersprungen: {bad[:5]}…", flush=True)
        pairs = [s for s in pairs if s.isascii() and s.isalnum()]

    for n, sym in enumerate(sorted(pairs)):
        if sym in cache["rows"]:
            continue
        if sym not in cache["first_open"]:
            first_raw = http_json(f"{API}/klines?symbol={sym}&interval=1d&startTime=0&limit=1")
            if not first_raw:
                continue
            cache["first_open"][sym] = int(first_raw[0][0])   # F5-Fix: 1 Request statt
            save_cache(cache)                                  # F6-Fix: Fortschritt persistsieren
        f0 = cache["first_open"][sym]                          # tagesweisem Loop (F4-Familie)
        if f0 > COV_CUTOFF:                                        # Abdeckung < 90 % → raus
            continue
        recent = klines_1d(sym, int(time.time() * 1000) - 90 * 86_400_000)
        if not recent:
            continue
        vol_med = float(np.median([k[2] for k in recent]))
        if vol_med < VOL_FLOOR_USD:
            cache["rows"][sym] = {"symbol": sym, "first_open": f0,
                                  "vol90_med_usd": round(vol_med, 0),
                                  "corr90_median_btc": None, "corr_points": 0,
                                  "note": "Volumen-Floor verfehlt (Historie ok)"}
            save_cache(cache)
            continue
        k = klines_1d(sym, SEL_START - 120 * 86_400_000, SEL_END)
        t = np.array([x[0] for x in k]); c = np.array([x[1] for x in k])
        b = np.array([btc_c[btc_pos[int(x)]] if int(x) in btc_pos else np.nan for x in t])
        med, npts = roll_corr_median(c, b)
        cache["rows"][sym] = {"symbol": sym, "first_open": f0,
                              "vol90_med_usd": round(vol_med, 0),
                              "corr90_median_btc": med, "corr_points": npts}
        save_cache(cache)                                          # crash-sicher je Kandidat
        if n % 10 == 0:
            print(f"  … {n + 1}/{len(pairs)} geprüft, {len(cache['rows'])} im Raster", flush=True)

    rows = [r for r in cache["rows"].values()
            if r.get("corr90_median_btc") is not None and not np.isnan(r["corr90_median_btc"])]
    rows.sort(key=lambda r: r["corr90_median_btc"])
    for i, r in enumerate(rows):
        r["rank"] = i + 1
    chosen = rows[0] if rows else None

    report = {
        "purpose": "D-45a Selektionsregel 3. Krypto-Asset (WP-020 §3/§6) — VORLAGE FÜR NUTZER-FREIGABE",
        "rule": {"window": "2018-03-01→2024-12-31 (NUR Selektion, D-21)",
                 "filters": ["USDT-Spot TRADING", "onboardDate ≤ 2021-11-22 (Vorfilter)",
                             "keine Hebel/Stablecoin/Fiat-Basen, kein PAXG",
                             "Abdeckung Selektionsfenster ≥ 90 % (erstes 1d-Open ≤ 2018-05-15)",
                             "Median-1d-QuoteVolumen 90 d ≥ 10 Mio USD"],
                 "criterion": "niedrigste mediane rollierende 90-d-Korrelation zu BTC"},
        "n_candidates_traded": len(pairs), "n_passing_filters": len(rows),
        "chosen": chosen, "top10": rows[:10],
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "engine": "pick_third_asset.py v2 (rate-limit-respektvoll, crash-sicherer Cache)",
    }
    p = os.path.join(OUT, "pick_third_asset_report.json")
    json.dump(report, open(p, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    report["report_sha256"] = sha256_file(p)
    json.dump(report, open(p, "w", encoding="utf-8"), indent=2, ensure_ascii=False)

    print("\n== TOP 10 (niedrigste Median-Korrelation zu BTC) ==", flush=True)
    for r in rows[:10]:
        print(f"  #{r['rank']:>2} {r['symbol']:<12} corr90med={r['corr90_median_btc']:.3f} "
              f"vol90={r['vol90_med_usd']/1e6:8.1f} Mio USD  first={r['first_open']}")
    print(f"\nGEWÄHLT (Regel): {chosen['symbol']} — corr90med={chosen['corr90_median_btc']:.3f}")
    print(f"Report: {p} (SHA {report['report_sha256'][:12]}…)")
    print("→ NUTZER-FREIGABE erforderlich, bevor das Asset gesammelt wird (D-45a).")

if __name__ == "__main__":
    main()
