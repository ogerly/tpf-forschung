#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
phase_f_klines.py — D-47: Volle 1m-Klines als separates Roh-Artefakt (BTCUSDT + ETHUSDT).

Roh-Kerzen OHLCV: open_time, open, high, low, close, volume, close_time, quote_volume,
trades, taker_buy_base, taker_buy_quote (N x 11, float64). S_total/SHA-Kanonik unangetastet (P-1).

Modi:
  fetch     — append-only Fetch mit Checkpoint je Batch (Crash-sicher, Resume ohne Re-Fetch)
  finalize  — .bin -> .npy + SHA + Manifest
  verify    — .npy-Prüfung: t1 ms-Einheit · t2 Monotonie · t4 Lücken · Cross-Check Close ≡ M1-Bestand
  selftest  — offline (synthetische Daten)

Lektionen F4–F7 (WP-020 §6): Pause je Request · 429/418-Retry-After-Backoff ·
Request-Hard-Cap · flush-Progress · Checkpoint-Persistenz · ASCII-Symbole.
"""
import argparse, calendar, hashlib, json, os, sys, time, urllib.request, urllib.error
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
KDIR = os.path.join(ROOT, "data", "klines")
BASE_URL = "https://data-api.binance.vision/api/v3/klines"
COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time",
        "quote_volume", "trades", "taker_buy_base", "taker_buy_quote"]
M1_START_UTC = {"BTCUSDT": (2017, 8, 17, 4, 0), "ETHUSDT": (2017, 8, 17, 4, 0)}
LIMIT, PAUSE_S, SAFETY_LAG_MS, MAX_REQUESTS = 1000, 0.25, 60_000, 20_000

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()

def http_json(url):
    for attempt in range(8):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "tpf-klines/1.0"})
            with urllib.request.urlopen(req, timeout=30) as r:
                data = json.loads(r.read().decode())
            time.sleep(PAUSE_S)
            return data
        except urllib.error.HTTPError as e:
            if e.code in (429, 418):
                wait = int(e.headers.get("Retry-After", "60") or 60)
                print(f"  ⚠ Rate-Limit {e.code} — warte {wait}s ({attempt + 1}/8)", flush=True)
                time.sleep(max(wait, 60))
            elif attempt == 7:
                raise
            else:
                time.sleep(2.0 * (attempt + 1))
        except Exception:
            if attempt == 7:
                raise
            time.sleep(2.0 * (attempt + 1))

def rows_from_batch(batch, now_ms):
    rows = []
    for k in batch:
        o = int(k[0])
        if int(k[6]) < now_ms - SAFETY_LAG_MS:          # nur abgeschlossene Kerzen (t3)
            rows.append([o, float(k[1]), float(k[2]), float(k[3]), float(k[4]),
                         float(k[5]), int(k[6]), float(k[7]), float(k[8]),
                         float(k[9]), float(k[10])])
    return rows

def t_checks(rows, last_row):
    """t1 (ms) + t2 (Monotonie, kein Duplikat) je Batch gegen letzten Bestandswert."""
    a = np.array(rows, dtype=np.float64)
    if a.size and (a[:, 0].min() < 1.4e12 or a[:, 0].max() >= 2.0e12):
        raise AssertionError("t1 FAIL: Timestamps nicht im ms-Bereich (µs-Risiko, D-47)")
    if last_row is not None:
        if a.size and a[0, 0] <= last_row[0]:
            raise AssertionError("t2 FAIL: kein Fortschritt/Duplikat")
    if a.size and len(a) > 1 and not (np.diff(a[:, 0]) > 0).all():
        raise AssertionError("t2 FAIL: Batch nicht monoton")

def mode_fetch(symbol):
    os.makedirs(KDIR, exist_ok=True)
    binp = os.path.join(KDIR, f"{symbol}_1m_full.bin")
    stp = os.path.join(KDIR, f"{symbol}_1m_full_state.json")
    y, mo, d, h, mi = M1_START_UTC[symbol]
    start_ms = calendar.timegm((y, mo, d, h, mi, 0, 0, 0, 0)) * 1000
    st = {"cursor": start_ms, "rows": 0, "done": False, "requests": 0, "unit": "ms"}
    if os.path.exists(stp):
        st.update(json.load(open(stp)))
        if st["done"]:
            print(f"{symbol}: bereits fertig ({st['rows']} Zeilen) — nichts zu tun"); return
    last_row = None
    if os.path.exists(binp) and st["rows"] > 0:
        with open(binp, "rb") as f:
            f.seek(-11 * 8, os.SEEK_END)
            last_row = np.frombuffer(f.read(11 * 8), dtype=np.float64)
    now_ms = int(time.time() * 1000)
    with open(binp, "ab") as f:
        while st["cursor"] < now_ms and not st["done"]:
            batch = http_json(f"{BASE_URL}?symbol={symbol}&interval=1m&startTime={st['cursor']}&limit={LIMIT}")
            if not batch:
                st["done"] = True
                break
            rows = rows_from_batch(batch, now_ms)
            t_checks(rows, last_row)
            if rows:
                np.array(rows, dtype=np.float64).tofile(f)
                f.flush()
                last_row = np.array(rows[-1], dtype=np.float64)
                st["rows"] += len(rows)
            st["cursor"] = int(batch[-1][0]) + 60_000
            st["requests"] += 1
            if st["requests"] > MAX_REQUESTS:
                json.dump(st, open(stp, "w"))
                raise RuntimeError(f"Hard-Cap {MAX_REQUESTS} Requests erreicht — Resume später")
            if st["requests"] % 250 == 0:
                json.dump(st, open(stp, "w"))
                dstr = dt_str(rows[-1][0]) if rows else "?"
                print(f"  … {symbol}: {st['rows']} Zeilen, bei {dstr}", flush=True)
            if len(batch) < LIMIT and int(batch[-1][6]) < now_ms - SAFETY_LAG_MS:
                st["done"] = True
            elif len(batch) < LIMIT:
                st["done"] = True   # Quelle hat bis 'jetzt' geliefert, Rest noch nicht geschlossen
    st["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    json.dump(st, open(stp, "w"))
    print(f"FETCH OK {symbol}: {st['rows']} Zeilen ({st['requests']} Requests, done={st['done']})", flush=True)

def dt_str(ms):
    return time.strftime("%Y-%m-%dT%H:%M", time.gmtime(ms / 1000))

def mode_finalize(symbol):
    binp = os.path.join(KDIR, f"{symbol}_1m_full.bin")
    stp = os.path.join(KDIR, f"{symbol}_1m_full_state.json")
    st = json.load(open(stp))
    assert st["done"], f"{symbol}: Fetch nicht abgeschlossen ({st['rows']} Zeilen)"
    n = int(os.path.getsize(binp) // (11 * 8))
    assert n == st["rows"], f"ZeilenMismatch: bin {n} ≠ state {st['rows']}"
    arr = np.fromfile(binp, dtype=np.float64).reshape(n, 11)
    out = os.path.join(KDIR, f"{symbol}_1m_full.npy")
    with open(out + ".tmp.npy", "wb") as f:
        np.save(f, arr)
    os.replace(out + ".tmp.npy", out)
    man = {"symbol": symbol, "interval": "1m", "unit": "ms", "columns": COLS,
           "rows": n, "first_open": dt_str(arr[0, 0]), "last_open": dt_str(arr[-1, 0]),
           "sha256": sha256_file(out),
           "purpose": "D-47 volle Klines (OHLCV+trades+taker) — separates Roh-Artefakt, P-1",
           "finalized_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    json.dump(man, open(os.path.join(KDIR, f"{symbol}_1m_full_manifest.json"), "w"), indent=2)
    print(f"FINALIZE OK {symbol}: {n} × 11 → {out} (SHA {man['sha256'][:12]}…)", flush=True)

def mode_verify(symbol):
    npy = os.path.join(KDIR, f"{symbol}_1m_full.npy")
    m1 = os.path.join(ROOT, "data", f"{symbol}_1m.npy")
    arr = np.load(npy)
    assert arr.shape[1] == 11
    assert arr[:, 0].min() >= 1.4e12 and arr[:, 0].max() < 2.0e12, "t1 FAIL"
    assert (np.diff(arr[:, 0]) > 0).all(), "t2 FAIL"
    gaps = int(np.sum(np.diff(arr[:, 0].astype(np.int64)) != 60_000))
    m1 = np.load(m1)
    i = np.searchsorted(arr[:, 0], m1[:, 0])
    ok = (i < len(arr)) & (i < len(arr)) & (arr[np.clip(i, 0, len(arr) - 1), 4] == m1[:, 1])
    covered = (i < len(arr)) & (arr[np.clip(i, 0, len(arr) - 1), 0] == m1[:, 0])
    mism = int(np.sum(~ok[covered]))
    print(f"VERIFY {symbol}: {arr.shape[0]}×11 · Lücken {gaps} · Cross-Check vs. M1-Bestand: "
          f"{int(covered.sum())} gemeinsame Kerzen, {mism} Close-Mismatches", flush=True)
    assert mism == 0, "Cross-Check FAIL: Close-Werte weichen vom M1-Bestand ab!"
    print("VERIFY OK", flush=True)

def mode_selftest():
    rows = [[1_700_000_000_000 + 60_000 * i, 1 + i, 2 + i, 0.5 + i, 1.5 + i, 10 * i,
             1_700_000_000_000 + 60_000 * i + 59_999, 15 * i, 3, 5 * i, 7 * i] for i in range(50)]
    t_checks(rows, None)
    t_checks(rows[:25], None)
    t_checks(rows[25:], rows[24])
    try:
        bad = [r[:] for r in rows[:10]]
        bad[5][0] *= 1000
        t_checks(bad, None)
        raise SystemExit("SELFTEST FAIL: t1 hat µs nicht erkannt")
    except AssertionError:
        pass
    try:
        t_checks(rows[10:20], rows[15])
        raise SystemExit("SELFTEST FAIL: t2 hat Duplikat-Fenster nicht erkannt")
    except AssertionError:
        pass
    print("SELFTEST OK (t1/t2-Logik offline)")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["fetch", "finalize", "verify", "selftest"])
    ap.add_argument("--symbol", nargs="+", default=["BTCUSDT", "ETHUSDT"])
    args = ap.parse_args()
    if args.mode == "selftest":
        mode_selftest(); return
    for s in args.symbol:
        assert s.isascii() and s.isalnum(), f"F6-Lektion: Symbol nicht ASCII/alnum: {s!r}"
        {"fetch": mode_fetch, "finalize": mode_finalize, "verify": mode_verify}[args.mode](s)

if __name__ == "__main__":
    main()
