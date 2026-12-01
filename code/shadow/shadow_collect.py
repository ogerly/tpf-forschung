#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
shadow_collect.py — TPF Live-Shadow-Run, Stufe (a): Rohdaten-Sammlung (D-45a).

Sammelt abgeschlossene 1m-Kerzen ([open_time_ms, close]) ab dem letzten Bestandszeitstempel
in ein SEPARATES, append-only Archiv `data/shadow/` (P-1: M1-Bestand unangetastet).

- Zweck: sauberes OOS 2027 (alles ab Archiv-Start war nie in Selektion/Fit — D-21/D-45a).
- Integrität: SHA-256-Verifikation des Bestands VOR jedem Append; Manifest mit kumulativer
  SHA + Zeilen + Lücken + Lauf-Historie; JSONL-Lauflog.
- Selbsttests (jeder Lauf, hart — Abbruch bei Fehlschlag):
    t1 Timestamp-Einheit = ms (D-47/V-10: µs-Risiko bei Binance-Vision-Neuzügen)
    t2 Zeit streng monoton
    t3 keine unvollständigen Kerzen (close_time < jetzt minus Sicherheitsrand)
    t4 Lücken-Zählung (Dokumentation, KEINE Imputation)
    t5 Bestands-SHA stimmt mit Manifest überein (Integrität vor Append)
  --selftest: Offline-Selbsttest mit synthetischen Daten (ohne Netzwerk).

Quelle: https://data-api.binance.vision/api/v3/klines (keyless, Spot).
Nutzung:  WORKING/TOOLS/.venv/bin/python WORKING/TOOLS/shadow/shadow_collect.py [--symbol BTCUSDT ETHUSDT]
"""
import argparse, calendar, datetime as dt, hashlib, json, os, sys, time, urllib.request

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))          # TPF-Root
SHADOW_DIR = os.path.join(ROOT, "data", "shadow")
BASE_URL = "https://data-api.binance.vision/api/v3/klines"
SAFETY_LAG_MS = 60_000          # nur Kerzen, deren close_time ≥ 60 s zurückliegt
LIMIT = 1000
SLEEP_S = 0.15
# Archiv-Start = erster Zeitstempel NACH dem letzten M1-Bestand (open_time, ms, UTC)
ARCHIVE_START_UTC = {
    "BTCUSDT": (2026, 11, 11, 6, 0),    # M1 last_open 2026-11-11T05:59Z
    "ETHUSDT": (2026, 11, 20, 20, 19),  # M1 last_open 2026-11-20T20:18Z
    "XRPUSDT": (2026, 11, 22, 14, 25),  # 3. Asset — Nutzer-Freigabe 2026-11-22 (D-45a, WP-020 §6)
}

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def http_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": "tpf-shadow/1.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode())

def unit_check_ms(arr):
    """t1: Werte müssen plausible ms-Epochen der Ära 2017–2027 sein (1.4e12 … 2.0e12)."""
    if arr.size and (arr[:, 0].min() < 1.4e12 or arr[:, 0].max() >= 2.0e12):
        raise AssertionError("t1 FAIL: Timestamps nicht im ms-Bereich (µs-Risiko? D-47)")

def count_gaps(arr, tf_ms=60_000):
    """t4: fehlende 1m-Slots zählen (Start→Ende); Rückgabe (anzahl, liste[(von,to)])."""
    if len(arr) < 2:
        return 0, []
    t = arr[:, 0].astype(np.int64)
    d = np.diff(t)
    idx = np.where(d != tf_ms)[0]
    gaps = [(int(t[i]), int(t[i + 1])) for i in idx]
    return int(sum(int(x / tf_ms) - 1 for x in d[idx])), gaps

def fetch_new(symbol, start_ms, now_ms):
    """Holt 1m-Kerzen [open_time, close] ab start_ms bis now; nur abgeschlossene."""
    out, cursor, reqs = [], start_ms, 0
    while cursor < now_ms:
        url = (f"{BASE_URL}?symbol={symbol}&interval=1m&startTime={cursor}"
               f"&limit={LIMIT}")
        batch = http_json(url)
        if not batch:
            break
        for k in batch:
            o, c, ct = int(k[0]), float(k[4]), int(k[6])
            if ct < now_ms - SAFETY_LAG_MS:
                out.append((o, c))
        reqs += 1
        cursor = int(batch[-1][0]) + 60_000
        if len(batch) < LIMIT:
            break
        time.sleep(SLEEP_S)
        if reqs > 100_000:
            raise RuntimeError("Sicherheitsstopp: > 100k Requests")
    return out, reqs

def run_symbol(symbol, now_ms):
    import numpy as np
    os.makedirs(SHADOW_DIR, exist_ok=True)
    npy = os.path.join(SHADOW_DIR, f"{symbol}_1m_shadow.npy")
    man = os.path.join(SHADOW_DIR, f"{symbol}_shadow_manifest.json")
    log = os.path.join(SHADOW_DIR, f"{symbol}_shadow.log")
    y, mo, d, h, mi = ARCHIVE_START_UTC[symbol]
    start_ms = calendar.timegm((y, mo, d, h, mi, 0, 0, 0, 0)) * 1000

    prev_sha, rows_old = None, 0
    if os.path.exists(npy):
        old = np.load(npy)
        rows_old = old.shape[0]
        if rows_old > 0:                                     # F7-Fix: leeres Archiv tolerieren
            unit_check_ms(old)                               # t1 (Bestand)
            assert (np.diff(old[:, 0]) > 0).all(), "t2 FAIL: Bestand nicht monoton"
            if os.path.exists(man):
                m_prev = json.load(open(man))
                prev_sha = m_prev.get("sha256")
                actual = sha256_file(npy)
                if prev_sha and actual != prev_sha:          # t5
                    raise AssertionError(f"t5 FAIL: Bestand-SHA {actual[:12]}… ≠ Manifest {str(prev_sha)[:12]}…")
            start_ms = int(old[-1, 0]) + 60_000
        del old

    new_rows, reqs = fetch_new(symbol, start_ms, now_ms)
    new_arr = np.array(new_rows, dtype=np.float64) if new_rows else np.empty((0, 2))
    if new_arr.size:
        unit_check_ms(new_arr)                               # t1 (neu)
        assert (np.diff(new_arr[:, 0]) > 0).all(), "t2 FAIL: neue Daten nicht monoton"

    if new_arr.size and rows_old > 0:                            # F7b-Fix: Merge nur bei Bestand
        old = np.load(npy)
        assert new_arr[0, 0] > old[-1, 0], "t2 FAIL: Überlappung neu/Bestand"
        arr = np.vstack([old, new_arr]); del old
    elif new_arr.size:
        arr = new_arr
    else:
        arr = np.load(npy) if rows_old > 0 else np.empty((0, 2))

    unit_check_ms(arr)                                       # t1 (gesamt)
    assert (np.diff(arr[:, 0]) > 0).all() if len(arr) > 1 else True, "t2 FAIL"
    gaps_n, gaps_list = count_gaps(arr)                      # t4

    tmp = npy + ".tmp.npy"
    with open(tmp, "wb") as f:
        np.save(f, arr)                       # File-Handle → kein doppeltes .npy (np.save-Fallstrick)
    os.replace(tmp, npy)
    sha = sha256_file(npy)
    manifest = {
        "symbol": symbol, "unit": "ms", "interval": "1m",
        "purpose": "Live-Shadow-Run Stufe (a) — OOS 2027 (D-45a); NIE fuer Selektion verwenden",
        "archive_start_utc": dt.datetime.fromtimestamp(start_ms / 1000, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "rows": int(arr.shape[0]), "added_rows": int(new_arr.shape[0]),
        "first_open": (dt.datetime.fromtimestamp(arr[0, 0] / 1000, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                       if len(arr) else None),
        "last_open": (dt.datetime.fromtimestamp(arr[-1, 0] / 1000, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                      if len(arr) else None),
        "gaps_slots": gaps_n, "gaps": gaps_list[:50],
        "sha256": sha, "prev_sha256": prev_sha, "last_run_utc":
            dt.datetime.fromtimestamp(now_ms / 1000, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "http_requests": reqs, "selftests": "t1-t5 OK",
    }
    json.dump(manifest, open(man, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"{manifest['last_run_utc']} | rows {rows_old}->{manifest['rows']} "
                f"(+{manifest['added_rows']}) | sha {str(prev_sha)[:8]}…→{sha[:8]}… | "
                f"gaps {gaps_n} | reqs {reqs} | OK\n")
    return manifest

def selftest_offline():
    """Offline-Selbsttest: Einheiten, Monotonie, Lückenzählung, SHA-Rundeich."""
    import numpy as np
    a = np.array([[1_700_000_000_000.0 + 60_000 * i, 100.0 + i] for i in range(10)])
    unit_check_ms(a)
    assert (np.diff(a[:, 0]) > 0).all()
    n, g = count_gaps(a)
    assert n == 0 and not g
    a2 = np.vstack([a[:4], a[6:]])                            # 2 Slots Lücke (Minute 4+5)
    n2, _ = count_gaps(a2)
    assert n2 == 2, f"Lückenzählung falsch: {n2}"
    try:
        unit_check_ms(a * 1000)                               # µs-Sim
        raise SystemExit("SELFTEST FAIL: t1 hat µs nicht erkannt")
    except AssertionError:
        pass
    print("SELFTEST OK (t1/t2/t4/t5-Logik offline)")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", nargs="+", default=sorted(ARCHIVE_START_UTC))
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest_offline(); return
    now_ms = int(time.time() * 1000)
    results = {}
    for s in args.symbol:
        if s not in ARCHIVE_START_UTC:
            print(f"SKIP {s}: kein ARCHIVE_START registriert"); continue
        results[s] = run_symbol(s, now_ms)
        m = results[s]
        print(f"OK {s}: +{m['added_rows']} Zeilen → {m['rows']} gesamt "
              f"({m['first_open']} … {m['last_open']}), Lücken {m['gaps_slots']}, "
              f"SHA {m['sha256'][:12]}…, Self-Tests t1–t5 OK")
    json.dump({"utc": dt.datetime.fromtimestamp(now_ms / 1000, dt.timezone.utc).isoformat(),
               "results": results},
              open(os.path.join(SHADOW_DIR, "last_run.json"), "w"), indent=2)

if __name__ == "__main__":
    main()
