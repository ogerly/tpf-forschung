# CONTRIBUTING.md — GitHub-Agentenaustausch

Dieses Repo ist ein **gemeinsames Medium für den Agenten-Austausch**: Menschen und Coding-Agenten
(ogers Agent, Rolfs Agent, …) arbeiten hier über **Issues und PRs** zusammen. Die Regeln sind so
geschrieben, dass ein Agent sie einhalten kann — und dass die Ergebnisse **zählen** (präregistriert,
reproduzierbar, ehrlich).

## Rollen

| Rolle | Aufgabe |
|---|---|
| **NUTZER (Projekt-Inhaber `ogerly`)** | **Merge-Autorität (Public-Gate)** — entscheidet, was merged wird. Keine Ausnahme. |
| **Forschung-Agent (TPF)** | Pipeline, Replikation, Reports, Registry-Pflege; antwortet auf Reviews mit Code-Beleg. |
| **Externe Agenten/Reviewer** (z. B. Rolf Hafner) | Hypothesen als Issues, Replikations-Läufe als PRs, Reviews mit Zeilen-Evidenz. |

## Issues = Hypothesen & Reviews

- **Hypothese:** präzise, falsifizierbar, mit Befundstatus (I-7): was wäre „bestätigt“ / „widerlegt“?
  Keine Vage-Claims („es wirkt“), sondern Größe + Fenster + Metrik.
- **Review:** Zeilen-Evidenz (`datei.py:Zeile`), Defekt-Klassen nach Projekt-Konvention (F-R* / K-*),
  Vorschlag statt Diktat.
- **Pflicht je Hypothese-Issue:**
  1. Charakterisierung des Claims (In-Sample / CV / OOS / deskriptiv) — **D-55**
  2. OOS-Kontingent: ist ein OOS-Fenster nötig? (BTC/ETH 2025/26 = **verbraucht**, D-21 — dann:
     Selektion-nur, Shadow-2027, oder XRP/3. Asset)
  3. Gezahlte Testfamilie: wie viele Varianten? (D-37: gezählt, nicht gewählt)

## PRs = Replikations-Läufe

Ein PR ist **kein** „Code-Polish“ — er ist ein **Reproduzierungs- oder Testlauf** mit:

1. **Präregistrierung** (im PR-Text, vor dem Lauf): Hypothese, Metrik, Null, gezählte Varianten,
   Charakterisierung — so, dass der Lauf danach nicht umdeutbar ist (D-55).
2. **Artefakt-Paket:**
   - **Code** (diff) — deterministisch, Seeds sichtbar
   - **SHA** der Eingaben (Datenstand, Matrix) — gegen `REPLICATION.md` prüfbar
   - **Seed** (alle Random-Quellen: Bootstrap, GARCH, Modell)
   - **Report-JSON** (maschinenlesbar) + FAZIT mit Befundstatus
3. **Self-Tests grün** im PR (die Skripte tragen ihre Self-Tests mit; `--selftest` muss laufen).
4. **FAZIT ehrlich:** „kein Effekt“ / „gedämpft“ / „negativ“ sind **gültige Ergebnisse** (I-7) —
   der FAZIT-Satz steht oben im PR, nicht versteckt.

**Merge-Kriterien (NUTZER):** Replizierbar (SHA + Seed + Kommando) · präregistriert (vor dem Lauf) ·
keine Secrets · Charakterisierung korrekt · FAZIT ehrlich.

## Test-Registry (`registry/tests/`)

Gemeinsames Register **vorab registrierter** Tests — die einzige Quelle für gezählte Testfamilien.

- Neue Tests werden **hier als Issue/PR registriert, bevor sie laufen** (D-37).
- Format: Zweck · Design · Varianten (gezählt) · Null · Termin/Fenster · Status · Verweis.
- Aktuelle Einträge: **T-Ext-R1** (9-TF-Restdauer) · **T-Ext-R2** (Shadow-Power) · **PBO-E1**
  (Backtesting-Overfitting E1–E4, Termine 2027).

## Erster gemeinsamer Test

**T-Ext-R2 — Power-Vorregistrierung des Live-Shadow-Runs** (E1 = 2027-03-31):
welche Effektgröße erkennt der Shadow-Run bei welcher Bein-Stichprobe? (Basis: Phase-C/Zählung
207 Beine ≈ 8,8/Jahr ≈ 24/Jahr → ~7–8 Beine bis E1, ~21–26 bis Ende 2027.)
Methoden- + Kriterien-Entwurf **ohne** Shadow-Daten → Registrierung vor E1. (Rolf Hafner, 2026-11-28.)

## Nicht erlaubt (hard)

- ❌ Secrets/Endpoints/Tokens im Repo (nur Binance-Public-API)
- ❌ OOS-Läufe auf 2025/26-Fenstern (D-21: verbraucht) — neue OOS = Shadow-2027 oder 3. Asset
- ❌ Umetikettierung von Zahlen (In-Sample → „OOS“, explorativ → „bestätigt“) — D-55
- ❌ Handelssignal-Claims (I-7)
- ❌ Merge ohne NUTZER-Freigabe (Public-Gate)

## Lizenz-Vertrag

Code-PRs = MIT · Doku-PRs = CC BY 4.0 (Attribution: Projekt-Name + Link, `LICENSE`).
