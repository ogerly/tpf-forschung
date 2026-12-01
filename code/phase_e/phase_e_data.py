#!/usr/bin/env python3
"""Phase E — Datenbasis ETHUSDT (TPF, WP-015 §4.1; M1-Disziplin, symbol-parametrisiert).

ETHUSDT, 9 Intervalle (1m, 5m, 15m, 30m, 1h, 4h, 6h, 12h, 1d), von Binance Vision
(data-api.binance.vision; Fallback api.binance.com) → `data/ETHUSDT_<tf>.npy`
[Öffnungszeit ms, Schlusskurs], nur abgeschlossene Kerzen — selbe Konvention wie
die BTCUSDT-Daten (M1, 2026-11-11).

Schritte (CLI):
  fetch    — alle 9 TFs laden (fortsetzbar, Rate-Limit-aware)
  verify   — Format-Check + 1m-Synthese + Cross-Check vs. nativ + Manifest (deterministisch)
  gaps     — Lücken-API-Verifikation (echte Marktunterbrechungen vs. Fetch-Artefakte)
  all      — fetch → verify → gaps
  selftest — isolierte Unit-Tests (ohne Netz)

OUT (separat von BTC-Kanonik, WP-015 §4.2 — BTC-`manifest.json`/`m1-*-report.json`
bleiben bit-exakt unangetastet):
  out/phase_e/eth_m1_verify_report.json
  out/phase_e/eth_m1_gaps_api_report.json
  data/manifest_eth.json

Nur Standardbibliothek + numpy. Keine Secrets, keine Cloud (Invariante I-2).
Pfad-Hinweis (AGENTS.md): Skript in WORKING/TOOLS/phase_e/ → Root = parents[3] = TPF-Ordner.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]  # Tiefpassfilter-verschiedener-Ordnung/
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "out" / "phase_e"

SYMBOL = "ETHUSDT"
HOSTS = ["https://data-api.binance.vision", "https://api.binance.com"]
# 2017-08-01T00:00Z — bewusst vor der Listung (2017-08-17), damit der wahre
# Serienanfang von der API geliefert wird (Verifikation: gaps, series_start).
SINCE_MS = 1_498_944_000_000

INTERVALS_MS = {
    "1m": 60_000,
    "5m": 300_000,
    "15m": 900_000,
    "30m": 1_800_000,
    "1h": 3_600_000,
    "4h": 14_400_000,
    "6h": 21_600_000,
    "12h": 43_200_000,
    "1d": 86_400_000,
}
ORDER = ["1m", "5m", "15m", "30m", "1h", "4h", "6h", "12h", "1d"]
ONE_M_MS = 60_000
PAUSE_S = 0.2


def iso(ms: int) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ms / 1000))


def log(msg: str) -> None:
    print(msg, flush=True)


def data_path(interval: str) -> Path:
    return DATA_DIR / f"{SYMBOL}_{interval}.npy"


# ---------------------------------------------------------------- Fetch


def http_json(url: str, timeout: int = 30) -> list:
    req = urllib.request.Request(url, headers={"User-Agent": "tpf-phase-e/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def save_candles(path: Path, chunks: list) -> np.ndarray:
    """Concat + Dedup (stabil) + atomar speichern (tmp + replace mit Retry, wie patternlab)."""
    a = np.concatenate(chunks) if chunks else np.empty((0, 2))
    if len(a):
        _, keep = np.unique(a[:, 0], return_index=True)
        a = a[np.sort(keep)]
    tmp = f"{path}.tmp-{uuid.uuid4().hex}.npy"
    np.save(tmp, a)
    deadline = time.time() + 30
    while True:
        try:
            os.replace(tmp, path)
            break
        except OSError:
            if time.time() > deadline:
                raise
            if not os.path.exists(tmp):
                np.save(tmp, a)
            time.sleep(1.0)
    return a


def fetch_interval(interval: str, since_ms: int = SINCE_MS, now_ms: int | None = None,
                   limit: int = 1000, sleep: float = 0.15, save_every: int = 25) -> int:
    """Alle Kerzen eines Intervalls ab since_ms laden. Fortsetzbar. Gibt neue Kerzen zurück."""
    step = INTERVALS_MS[interval]
    now_ms = now_ms or int(time.time() * 1000)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = data_path(interval)
    have = np.load(path) if os.path.exists(path) else np.empty((0, 2))
    chunks = [have] if len(have) else []
    start = int(have[-1, 0]) + step if len(have) else since_ms
    pages = 0
    added = 0
    t0 = time.time()
    log(f"  {interval}: Start, habe {len(have):,} Kerzen, von {iso(start)} → {iso(now_ms)}")
    while start < now_ms:
        data, err = None, None
        for attempt in range(6):
            for host in HOSTS:
                url = (f"{host}/api/v3/klines?symbol={SYMBOL}&interval={interval}"
                       f"&startTime={start}&limit={limit}")
                try:
                    data = http_json(url)
                    break
                except urllib.error.HTTPError as e:
                    err = e
                    if e.code in (418, 429):
                        time.sleep(min(60, 2 ** (attempt + 1)))
                except Exception as e:  # noqa: BLE001
                    err = e
            if data is not None:
                break
            time.sleep(min(30, 2 ** attempt))
        if data is None:
            save_candles(path, chunks)
            raise RuntimeError(f"Abruf {interval} ab {iso(start)} fehlgeschlagen: {err}")
        if not data:
            break
        arr = np.array([[k[0], k[4]] for k in data if k[6] < now_ms], dtype=np.float64)
        if len(arr) == 0:
            break
        chunks.append(arr)
        added += len(arr)
        start = int(arr[-1, 0]) + step
        pages += 1
        if pages % save_every == 0:
            save_candles(path, chunks)
            chunks = [np.load(path)]
            dt = time.time() - t0
            log(f"  {interval}: {len(chunks[0]):,} Kerzen, bis {time.strftime('%Y-%m-%d', time.gmtime(start / 1000))} ({dt:.0f} s)")
        if len(data) < limit:
            break
        time.sleep(sleep)
    save_candles(path, chunks)
    log(f"  {interval}: fertig, {added:,} neue Kerzen, gesamt {len(chunks[0]):,} ({time.time() - t0:.0f} s)")
    return added


def cmd_fetch() -> int:
    for tf in ORDER:
        fetch_interval(tf)
    return 0


# ---------------------------------------------------------------- Verify


def load_tf(tf: str) -> np.ndarray:
    path = data_path(tf)
    a = np.load(path)
    if a.ndim != 2 or a.shape[1] != 2:
        raise ValueError(f"{path}: erwartet 2 Spalten [Zeit ms, Close], hat {a.shape}")
    return a.astype(np.float64, copy=False)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_native(tf: str, t: np.ndarray, c: np.ndarray) -> dict:
    iv = INTERVALS_MS[tf]
    n = int(t.size)
    if n == 0:
        return {"rows": 0, "ok": False, "problems": ["leer"]}
    diffs = np.diff(t)
    dups = int(np.sum(diffs == 0))
    gap_mask = diffs != iv
    gaps = int(np.sum(gap_mask))
    max_gap_ms = int(diffs[gap_mask].max()) if gaps else 0
    aligned = bool(np.all(t % iv == 0))
    finite = bool(np.all(np.isfinite(c)) and np.all(c > 0))
    problems: list[str] = []
    if dups:
        problems.append(f"{dups} Duplikate")
    if not aligned:
        problems.append("nicht auf Intervall-Grenzen ausgerichtet")
    if not finite:
        problems.append("nicht-finite oder nicht-positive Close-Werte")
    gap_detail = []
    if gaps:
        for idx in np.where(gap_mask)[0][:50]:
            gap_detail.append({
                "from": iso(int(t[idx])),
                "to": iso(int(t[idx + 1])),
                "missing_candles": int((t[idx + 1] - t[idx]) // iv - 1),
            })
    return {
        "rows": n,
        "first": iso(int(t[0])),
        "last_open": iso(int(t[-1])),
        "duplicates": dups,
        "gaps": gaps,
        "max_gap_ms": max_gap_ms,
        "gaps_detail": gap_detail,
        "gaps_api_confirmed": None,  # wird von gaps-Schritt gesetzt
        "aligned": aligned,
        "monotonic_strict": bool(dups == 0 and gaps == 0),
        "close_finite_positive": finite,
        "ok": not problems,
        "problems": problems,
    }


def synthesize_from_1m(t1: np.ndarray, c1: np.ndarray, iv: int) -> tuple[np.ndarray, np.ndarray]:
    """Höhere TF aus 1m (nur abgeschlossene Kerzen) — Logik 1:1 = m1_verify_data.py (M1, BTC).

    Kerze mit Open T (T ≡ 0 mod iv) ist abgeschlossen, wenn
    T + iv <= t_last_1m + 60 s. Close = letzter 1m-Close in [T, T+iv).
    """
    last_completed_1m = int(t1[-1]) + ONE_M_MS
    bucket_starts = (t1 // iv) * iv
    uniq, idx_first = np.unique(bucket_starts, return_index=True)
    idx_last = np.searchsorted(t1, uniq + iv, side="left") - 1
    valid = (uniq + iv) <= last_completed_1m
    valid &= idx_last >= idx_first
    return uniq[valid].astype(np.float64), c1[idx_last[valid]].astype(np.float64)


def crosscheck(T_s: np.ndarray, C_s: np.ndarray,
               T_n: np.ndarray, C_n: np.ndarray) -> dict:
    """Synthese vs. nativ: im gemeinsamen Zeitbereich exakter Close-Match erwartet."""
    pos = np.searchsorted(T_n, T_s, side="left")
    in_native = (pos < T_n.size) & (T_n[np.minimum(pos, T_n.size - 1)] == T_s)
    common_idx_s = np.where(in_native)[0]
    common_idx_n = pos[common_idx_s]
    n_common = int(common_idx_s.size)
    mismatch = C_s[common_idx_s] != C_n[common_idx_n]
    n_mismatch = int(np.sum(mismatch))
    first_mm = []
    if n_mismatch:
        for i in np.where(mismatch)[0][:5]:
            j = common_idx_s[i]
            first_mm.append({
                "time": iso(int(T_s[j])),
                "synthetic_close": float(C_s[j]),
                "native_close": float(C_n[common_idx_n[i]]),
            })
    return {
        "synthetic_rows": int(T_s.size),
        "native_rows": int(T_n.size),
        "common": n_common,
        "close_mismatches": n_mismatch,
        "synthetic_only": int(T_s.size - n_common),
        "native_only": int(T_n.size - n_common),
        "synthetic_last": iso(int(T_s[-1])) if T_s.size else None,
        "native_last": iso(int(T_n[-1])) if T_n.size else None,
        "first_mismatches": first_mm,
        "ok": n_mismatch == 0,
    }


def cmd_verify() -> int:
    for tf in ORDER:
        p = data_path(tf)
        if not p.exists():
            log(f"FEHLER: fehlt: {p} (zuerst: phase_e_data.py fetch)")
            return 1

    t1, c1 = load_tf("1m")[:, 0], load_tf("1m")[:, 1]
    generated = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    report = {
        "milestone": "M1-Disziplin (Phase E, ETHUSDT)",
        "phase": "E",
        "generated_utc": generated,
        "data_dir": str(DATA_DIR),
        "source": "Binance Vision (data-api.binance.vision; Fallback api.binance.com), Fetch " + generated,
        "symbol": SYMBOL,
        "convention": "[Öffnungszeit ms, Schlusskurs], nur abgeschlossene Kerzen",
        "canonical": "1m-synthesierte Reihe (WH-001 D-8: Höheres aus 1m, synchrone Zeitstempel)",
        "tfs": {},
    }
    manifest = {
        "symbol": SYMBOL,
        "generated_utc": generated,
        "source": f"Phase-E-Fetch {generated} (Binance Vision; npy = [Öffnungszeit ms, Schlusskurs], abgeschlossene Kerzen)",
        "note": ("Kanonische Reihe für M2-ETH = aus 1m synthetisiert (synchrone Zeitstempel); "
                 "nativ geladene Dateien = Cross-Check-Referenz. "
                 "BTC-manifest (data/manifest.json, symbol BTCUSDT) bleibt unangetastet."),
        "files": {},
    }

    all_ok = True
    for tf in ORDER:
        t, c = load_tf(tf)[:, 0], load_tf(tf)[:, 1]
        entry: dict = {"native": check_native(tf, t, c)}
        if tf != "1m":
            Ts, Cs = synthesize_from_1m(t1, c1, INTERVALS_MS[tf])
            entry["synthetic_from_1m"] = {
                "rows": int(Ts.size),
                "first": iso(int(Ts[0])) if Ts.size else None,
                "last": iso(int(Ts[-1])) if Ts.size else None,
            }
            entry["crosscheck"] = crosscheck(Ts, Cs, t, c)
            entry["ok"] = entry["native"]["ok"] and entry["crosscheck"]["ok"]
        else:
            entry["ok"] = entry["native"]["ok"]
        if not entry["ok"]:
            all_ok = False
        report["tfs"][tf] = entry

        f = data_path(tf)
        st = f.stat()
        manifest["files"][tf] = {
            "file": f"{SYMBOL}_{tf}.npy",
            "sha256": sha256(f),
            "bytes": st.st_size,
            "rows": entry["native"]["rows"],
            "first": entry["native"]["first"],
            "last_open": entry["native"]["last_open"],
            "role": "basis" if tf == "1m" else "cross-check (kanonisch = 1m-synthese)",
        }

    report["overall_ok"] = all_ok
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "eth_m1_verify_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    (DATA_DIR / "manifest_eth.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))

    log(f"{'TF':<5} {'Zeilen':>10} {'von':<20} {'bis (open)':<20} {'Lücken':>6} {'Synthese':>10} {'Match':>6}  Status")
    for tf in ORDER:
        e = report["tfs"][tf]
        n = e["native"]
        syn = e.get("synthetic_from_1m", {}).get("rows", "—")
        cc = e.get("crosscheck")
        match = f"{cc['common'] - cc['close_mismatches']}/{cc['common']}" if cc else "—"
        note = "" if n["gaps"] == 0 else f"  [{n['gaps']} Lücken — API-Prüfung: gaps]"
        probs = (n.get("problems") or []) + (cc.get("problems", []) if cc and "problems" in cc else [])
        if tf != "1m" and cc and not cc["ok"]:
            probs.append("Close-Mismatch im Cross-Check")
        line_ok = e["ok"]
        log(f"{tf:<5} {n['rows']:>10,} {n['first']:<20} {n['last_open']:<20} {n['gaps']:>6} {str(syn):>10} {match:>6}  {'OK' if line_ok else 'FEHLER: ' + '; '.join(probs)}{note}")
    log()
    log(f"Gesamt: {'OK — Format + Cross-Check bestanden (Lücken: separate API-Prüfung)' if all_ok else 'FEHLER — Details im Report'}")
    log(f"Report:   {OUT_DIR / 'eth_m1_verify_report.json'}")
    log(f"Manifest: {DATA_DIR / 'manifest_eth.json'}")
    return 0 if all_ok else 1


# ---------------------------------------------------------------- Gaps


def fetch_klines(start_ms: int, limit: int = 10, retries: int = 3) -> list:
    url = (f"{HOSTS[0]}/api/v3/klines?symbol={SYMBOL}&interval=1m"
           f"&startTime={start_ms}&limit={limit}")
    last_err = None
    for attempt in range(retries):
        try:
            return http_json(url)
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as e:
            last_err = e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"API-Abruf fehlgeschlagen (Versuch {retries}): {url} — {last_err}")


def check_gap(last_ms: int, next_ms: int) -> dict:
    """Letzte Kerze `last`, nächste lokale Kerze `next`. Existiert dazwischen eine API-Kerze?"""
    rows = fetch_klines(last_ms, limit=10)
    if not rows:
        return {"confirmed": False, "reason": "API lieferte keine Kerzen ab startTime", "api_rows": 0}
    after = [int(r[0]) for r in rows if int(r[0]) > last_ms]
    if not after:
        return {"confirmed": False, "reason": "API: keine Kerze nach 'last' (unerwartet)", "api_rows": len(rows)}
    second = after[0]
    if second == next_ms:
        return {"confirmed": True, "reason": "API-Kerze direkt vor 'next' — keine Kerzen im Lückenfenster", "api_second": iso(second)}
    return {
        "confirmed": False,
        "reason": f"API liefert Kerze bei {iso(second)} — lokale Reihe hat dort eine Lücke (Fetch-Artefekt?)",
        "api_second": iso(second),
    }


def cmd_gaps() -> int:
    a = np.load(data_path("1m"))
    t = a[:, 0].astype(np.int64)
    diffs = np.diff(t)
    gap_idx = np.where(diffs != ONE_M_MS)[0]

    report = {
        "check": "Phase-E Lücken-API-Verifikation (Binance Vision, ETHUSDT)",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "series_start": {"local_first": iso(int(t[0])), "api_check": None},
        "gaps": [],
        "all_confirmed": False,
    }

    # 1) Serienanfang: API-erste-Kerze ab 2017-08-01T00:00Z
    day0 = 1_498_944_000_000
    rows = fetch_klines(day0, limit=3)
    first_api = int(rows[0][0]) if rows else None
    report["series_start"]["api_first"] = iso(first_api) if first_api is not None else None
    report["series_start"]["confirmed"] = (first_api == int(t[0]))
    report["series_start"]["note"] = (
        f"{iso(int(t[0]))} = wahrer Beginn von {SYMBOL} (API bestätigt)"
        if report["series_start"]["confirmed"] else "WARNUNG: API-Start != lokale erste Kerze")
    log(f"Serienanfang: lokal {report['series_start']['local_first']}, API {report['series_start']['api_first']} → {'✓' if report['series_start']['confirmed'] else '⚠'}")
    time.sleep(PAUSE_S)

    # 2) Jede Lücke
    all_ok = bool(report["series_start"]["confirmed"])
    for i, idx in enumerate(gap_idx, 1):
        last_ms = int(t[idx])
        next_ms = int(t[idx + 1])
        missing = int((next_ms - last_ms) // ONE_M_MS - 1)
        entry = {"no": i, "from": iso(last_ms), "to": iso(next_ms), "missing_candles": missing}
        try:
            entry.update(check_gap(last_ms, next_ms))
        except RuntimeError as e:
            entry.update({"confirmed": False, "reason": str(e)})
        entry["ok"] = bool(entry.get("confirmed"))
        all_ok = all_ok and entry["ok"]
        report["gaps"].append(entry)
        mark = "ECHTE LÜCKE ✓" if entry["ok"] else "FEHLER: " + entry.get("reason", "?")
        log(f"#{i:>2} {entry['from']} → {entry['to']}  ({missing:,} Kerzen)  {mark}")
        time.sleep(PAUSE_S)

    report["all_confirmed"] = all_ok
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "eth_m1_gaps_api_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))

    # 3) Rücktrag in verify-Report + manifest_eth.json
    verify_path = OUT_DIR / "eth_m1_verify_report.json"
    if verify_path.exists():
        rep = json.loads(verify_path.read_text())
        if "tfs" in rep and "1m" in rep["tfs"] and "native" in rep["tfs"]["1m"]:
            rep["tfs"]["1m"]["native"]["gaps_api_confirmed"] = all_ok
            rep["tfs"]["1m"]["native"]["gaps_api_note"] = (
                f"Alle Lücken als echte Marktunterbrechungen bei Binance API-verifiziert "
                f"({rep['generated_utc']}, phase_e_data.py gaps)" if all_ok
                else "Nicht alle Lücken API-verifiziert — siehe out/phase_e/eth_m1_gaps_api_report.json")
            verify_path.write_text(json.dumps(rep, indent=2, ensure_ascii=False))
    manifest_path = DATA_DIR / "manifest_eth.json"
    if manifest_path.exists():
        man = json.loads(manifest_path.read_text())
        if "files" in man and "1m" in man["files"]:
            n_gaps = len(report["gaps"])
            man["files"]["1m"]["gaps_api_confirmed"] = all_ok
            man["files"]["1m"]["gaps_note"] = (
                f"{n_gaps} Lücken = echte Binance-Marktunterbrechungen (API-verifiziert {report['generated_utc']}); "
                "Datenstand = vollständig bezogen auf die Quelle" if all_ok
                else "Lücken-API-Prüfung: NICHT vollständig bestätigt — Details out/phase_e/eth_m1_gaps_api_report.json")
            manifest_path.write_text(json.dumps(man, indent=2, ensure_ascii=False))

    n_ok = sum(1 for g in report["gaps"] if g["ok"])
    log("")
    log(f"Ergebnis: {n_ok}/{len(report['gaps'])} Lücken als echte Marktunterbrechungen bestätigt"
        + (" — Datensatz ist bezogen auf die Quelle VOLLSTÄNDIG." if all_ok else " — ACHTUNG, Details im Report."))
    return 0 if all_ok else 1


# ---------------------------------------------------------------- Selftest


def selftest() -> int:
    """Isolierte Tests der deterministischen Kernfunktionen (ohne Netz)."""
    t0 = 1_599_998_400_000  # 2020-09-13T12:00:00Z — auf Stunde (und Minute) ausgerichtet
    fails: list[str] = []

    # 1) synthesize_from_1m: 2 Tage 1m → 1h: 48 abgeschlossene Stundenkerzen
    #    (Datenende exakt auf Stunden-Grenze → auch die letzte Stunde ist vollständig abgeschlossen)
    n = 2 * 1440
    t1 = (t0 + np.arange(n) * ONE_M_MS).astype(np.float64)
    c1 = np.arange(1, n + 1, dtype=np.float64)
    Ts, Cs = synthesize_from_1m(t1, c1, 3_600_000)
    expect_rows = n // 60  # 2880 Min → 48 Stunden, alle abgeschlossen (Ende exakt auf Stunden-Grenze)
    if len(Ts) != expect_rows:
        fails.append(f"synthesize rows: {len(Ts)} != {expect_rows}")
    if len(Ts) and int(Ts[0]) != t0:
        fails.append(f"synthesize first: {int(Ts[0])} != {t0}")
    if len(Ts) and float(Cs[0]) != float(c1[59]):
        fails.append(f"synthesize close: {Cs[0]} != {c1[59]}")
    if len(Ts) and int(Ts[-1]) != t0 + 47 * 3_600_000:
        fails.append(f"synthesize last: {int(Ts[-1])} != {t0 + 47 * 3_600_000}")
    if len(Ts) and float(Cs[-1]) != float(c1[48 * 60 - 1]):
        fails.append(f"synthesize last close: {Cs[-1]} != {c1[48 * 60 - 1]}")

    # 2) crosscheck: exakter Match + Mismatch-Erkennung
    Tn = Ts.copy()
    Cn_ok = Cs.copy()
    r = crosscheck(Ts, Cs, Tn, Cn_ok)
    if not (r["ok"] and r["close_mismatches"] == 0 and r["common"] == len(Ts)):
        fails.append(f"crosscheck ok-fall: {r}")
    Cn_bad = Cn_ok.copy()
    Cn_bad[5] = Cn_bad[5] + 1.0
    r2 = crosscheck(Ts, Cs, Tn, Cn_bad)
    if not (not r2["ok"] and r2["close_mismatches"] == 1):
        fails.append(f"crosscheck mismatch-fall: {r2}")

    # 3) check_native: Duplikate + Ausrichtung + Lücken
    t_ok = (t0 + np.arange(100) * ONE_M_MS).astype(np.float64)
    c_ok = np.ones(100)
    r3 = check_native("1m", t_ok, c_ok)
    if not (r3["ok"] and r3["gaps"] == 0 and r3["duplicates"] == 0):
        fails.append(f"native ok-fall: {r3}")
    t_dup = np.insert(t_ok, 10, t_ok[10])
    r4 = check_native("1m", t_dup, c_ok)
    if not (not r4["ok"] and r4["duplicates"] == 1):
        fails.append(f"native dup-fall: {r4}")
    t_unaligned = t_ok + 1_000
    r5 = check_native("1m", t_unaligned, c_ok)
    if not (not r5["ok"] and not r5["aligned"]):
        fails.append(f"native alignment-fall: {r5}")
    t_gap = np.concatenate([t_ok[:50], t_ok[60:]])
    r6 = check_native("1m", t_gap, c_ok)
    if not (r6["gaps"] == 1 and len(r6["gaps_detail"]) == 1
            and r6["gaps_detail"][0]["missing_candles"] == 10):
        fails.append(f"native gap-fall: {r6}")

    # 4) Pfad-Resolution (AGENTS.md Root-Anchor): ROOT muss der TPF-Ordner sein
    if ROOT.name != "Tiefpassfilter-verschiedener-Ordnung":
        fails.append(f"ROOT falsch aufgelöst: {ROOT}")

    if fails:
        for f in fails:
            log(f"SELFTEST FEHLER: {f}")
        return 1
    log("SELFTEST: 4/4 Kern-Tests OK (synthesize, crosscheck, native-checks, ROOT-Resolution)")
    return 0


# ---------------------------------------------------------------- Main


def main() -> int:
    if len(sys.argv) < 2:
        log("Nutzung: phase_e_data.py [fetch|verify|gaps|all|selftest]")
        return 1
    cmd = sys.argv[1]
    if cmd == "selftest":
        return selftest()
    if cmd == "fetch":
        return cmd_fetch()
    if cmd == "verify":
        return cmd_verify()
    if cmd == "gaps":
        return cmd_gaps()
    if cmd == "all":
        rc = cmd_fetch()
        if rc:
            return rc
        rc = cmd_verify()
        if rc:
            return rc
        return cmd_gaps()
    log(f"Unbekanntes Kommando: {cmd}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
