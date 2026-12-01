# WH-003 — Robo-Trader-Entscheidungskette (lückenlos: Versuche, Verwerfungen, Erkenntnisse)

> **Scope:** TPF-Strang · Robo-Trader-Testcase ($1.000-Bots auf BTC-Historie mit dem trainierten Modell m4-v1.0)
> **Status:** AKTIV (v5b-FINAL 2026-11-26 → v5c-Design + **NUTZER-GO 2026-11-26 ≈17:45 → Phase A gelaufen
> 2026-11-26/27** (OPEN 16/1.017 INVALID · BLIND 13/1.017; WP-026 §15/§16) — **FAZIT P-3: LLM > Mechanik
> (9/9 BLIND-vs-v3), Austausch > kein Austausch NEIN (Homogenisierung 6→3 Pfade) → P-3 NICHT
> operationalisierbar (artefaktfrei) → TPF-2b BLOCKED, P-3 PAUSIERT, Phase B/C-Vorschlag: nicht ausführen**;
> offen: TPF-2a/3/4/8 + WP-Close (Max-5); Commit = Nutzer) — wird pro Runde erweitert, nie überschrieben
> · **RUNDE 2026-11-29 (v6-FREI G3+G4, WP-033): 54/54 Instanzen gelaufen** (9 freie Bots × 3 Seeds × 2 Arme, 9.180 Calls, 3 INVALID = 0,03 %; keine Foren — Tagebuch + Selbstwahl + Budget 170) → **FAZIT (I-7): 54/54 über Zufall-min, 43/54 über Zufall-max — die LLM-Lesart ist kein Rauschen; kein Bot-Ø über DCA/B&H (11/54 über B&H) · KREUZVERGLEICH 8/9 Bots besser masked (explorativ p ≈ 0,039): Trainings-Vorwissen bremst · F1 negativ: keine seed-stabilen Handschriften (Within-CV > Between-CV); masked halbiert die Streue** · Details: §9 + WP-033 §11
> · **RUNDE 2026-11-27 (Agent-Brief + v6-FREI):** 5/5 Frontier-Antworten + Claude-Meta verifiziert (WP-031/032
> closed) · **NUTZER-PIVOT:** die Maschine entscheidet, Persönlichkeit emergiert (Bot-Tagebuch), der Mensch
> = Auditor · Regel-Audit (27 Regeln) · **P-3 ENDGÜLTIG BEENDET** · **v6-FREI registriert (WP-033): freie
> Bots mit Gedächtnis** · offen: G1' (D-V6-2/4/6/7) → G2-Umbau
> **Verhältnis zum WP:** `WORKPAPER/WP-2026-11-23-SPEC-TPF-robo-trader-testcase-1000-usd.md` (WP-026) = detaillierte
> Sessions-Akte (§6a–§13 mit Wortlauten, Tabellen, Artefakten). **Diese WH = die stabile, chronologische
> Entscheidungskette** (Decision-Promotion: was nur im WP lebt, existiert nicht für das System).
> **Labor-Rahmen (I-7):** Alle Ergebnisse sind deskriptiv (1 BTC-Historie = 1 Stichprobe), kein Edge-Claim,
> kein OOS — der ehrliche OOS-Test jeder Modell-Generation bleibt Live-Shadow-2027 (D-45a).

---

## 1. Auftrag (Nutzer, 2026-11-23, sinngemäß)

„Robots anhand unseres Modells handeln lassen — alle starten mit **1000 $**, simuliert auf vorhandenen
BTC-Datensätzen, und wir schauen, **was bis heute bei den einzelnen Maschinen rauskommt**. Dadurch sehen
wir, **ob Maschinen besser verstehen und entscheiden können**."

- **NVIDIA-Klärung (WP-026 §3):** „NVIDIA Studio" = Kreative-Suite (unpassend); Cloud (Brev/NIM) = D-5-Konflikt
  („Lokal, kein Cloud"). **Entscheidung: lokal bleiben** — Simulation = CPU (NumPy), GPU (RTX 32 GB) steckt
  bereits lokal drin (Training + LM-Studio-LLM).
- **Entparkung F-1** (WP-001: „Paper-Bot parkiert"): Nutzer hat das Thema ausdrücklich geöffnet → entparkt.
- **Modell:** m4-v1.0 (HGBR-Quantile amp/dur, k3×p50, 12h, 391 Features, Freeze af72229d…, In-Sample-Trainingsfenster) —
  das **einzige** Entscheidungsorgan der Bots (seit v3).

## 2. Invarianten (NUTZER-Kernregeln — gelten in ALLEN Versionen)

| Invariante | Bedeutung |
|---|---|
| Start | 1.000 USDT je Bot, volle USDT je Kauf |
| **Verlust-Verbot** | Eine Position wird **nie mit Verlust geschlossen** (Realisations-Regel; unverwirklichter Drawdown = gemessen, nicht verboten) |
| **Deckel** | Re-Entry nur ≤ Ausstieg × (1−f)² — die **Nachkauf-Zone** („geparktes Kapital zu deutlich günstigeren Konditionen nachkaufen") |
| Fee | 0,4 % Round-Trip (Sensitivität 0,2 %) |
| Kausalität | Entscheidung nur mit Daten bei t; Ausführung = erste 1m-Close **nach** t (D-4) |
| Fenster | 2018-03-11 → 2026-11-11 (S_total-Kanonik); Seed 42 |
| **9 Bots = 3 Takt × 3 Confidence** | Takt: G1 = 5m · G2 = 12h · G3 = 1d (Reaktions-Auflösung) · Confidence-Schwelle: H = 1× / M = 2× / 0 = 4× des Fee-Bodens (Spalte 0 zusätzlich: nur Moves mit Restdauer ≥ 7 d) · Geduld: H = 1 / M = 2 / 0 = 3 (konsekutive abwärts-Bars bis SELL — **Ausstiegs**-Geduld) |

## 3. Design-Prinzipien (NUTZER 2026-11-26, bindend — rangen über alle Roboter-Specs)

- **P-1 KEINE MARKT-REGELN für die Bots.** Ein-/Ausstieg kommt **nur** aus trainiertem Modell + Persönlichkeit.
  Externe Gates (MA200-Schwelle, 10 k$, „nur auf Stärke", Konsens-Majorität) sind **untersagt**.
  *(Konsequenz: v2-V2-3 [10 k$] und v4-[d200_1d>0] wurden vom Nutzer widerrufen — s. Kette.)*
- **P-2 Die 9 Persönlichkeiten sind Annäherungen.** Ziel: **den einen finden, der es hinbekommt** — alle
  anderen sind Annäherungen daran.
- **P-3 Der Gewinner definiert das Ziel.** „Wenn wir einen haben, der es hinbekommt, haben wir den richtigen
  Trainingsdatensatz und die Entscheidung." → Lesart des Gewinners (Takt × Confidence × Geduld) = **Kandidat
  für den Trainings-Target der nächsten Modell-Runde** (v1.1/m4-v2); Feld wird gegen den neuen Target neu
  durchgespielt (Kofizierung von Modell und Entscheidung).

## 4. Die Kette (chronologisch, lückenlos)

### 4.1 v1 — „21 Robots" (Registrierung 2026-11-24, Erstlauf 2026-11-25)
- **Design:** 9 Modell-Bots + 9 Regel-Zwillinge (Verdichtung/Ausbruch/Fächer) + Qwen-Agent + 3 Referenzen
  (B&H, DCA, Zufall). Dosen H 100 % / M 50 % / 0 25 % gestaffelt. Bewertung: Zyklus-Note + Richtung + Peak-Treffer.
- **Ergebnis (I-7):** **Kein aktiver Bot schlägt DCA (13.143 $) oder B&H (8.417 $).** ABER: Modell schlägt
  seine Regel-Zwillinge **3,5×** (G1-H 0,059 vs. Z1-H 0,017 BTC) → der Zustandsvektor trägt Information über
  Simple-Regeln hinaus, reicht aber nicht an Halten heran.
- **Erkenntnisse v1:**
  - **E-v1-1 Deckel = dominante Kraft:** nach dem letzten Verkauf sperren sich die Bots in einem Markt, der
    nie unter den Deckel zurückkehrt, selbst aus (G1 seit 2023-10, G2 seit 2020-07, Z3 seit 2019).
  - **E-v1-2 G3-Spitzen-Exit feuerte nie** (Ext-p90 UND Restweg ≤ 1 % koinzidierten in 8,7 J. nicht) → G3 = versehentliche Holder.
  - **E-v1-3 Zyklus-Note unter Verlust-Verbot = Tautologie** (15/0 „gut" ist Konstruktionsfolge, kein Befund).
  - **E-v1-4 R-Zufall = Gebühren-Tod** (310 Trades, 447 $ Fees, −57 %) — die ehrliche Mindestbotschaft des Daytrading-Regimes.
  - **E-v1-5 Peaks:** 2017/18 strukturell unerreichbar (vor Fenster); 2021 + 2025/26: **kein** System-Bot auch nur nahe
    (27–51 % unter Peak) — **als Einziger traf R-Zufall beide** (91 %/3 d, 98 %/4 d) → **Lektion: Peak-Treffer muss
    gegen die Zufalls-Baseline bewertet werden**, sonst belohnt man Glück.
- **Verwerfung (Nutzer, 2026-11-25):** „Alle 21 Robots sind Beispiele, wie es NICHT geht. Es geht um GUTE Gains —
  die richtigen ENDPUNKTE auf lange Sicht." + „STOPP vor weiteren Robots: erst nachvollziehen, WIE sie entschieden
  haben" (Runde 5).
- **Smoking Gun Runde 5:** G1-/G2-/G3-H/M/0 handelten **bit-identische Zeitpunkte** — die „Risiko"-Dosis
  (100/50/25 %) erzeugte **kein eigenes Verhalten**. → **V2-8: Risiko = Zeithorizont/Geduld, nicht Dosis.**

### 4.2 v2 — „Tages-Trend + 10 k$ + Zeitzonen" (Registrierung 2026-11-25)
- **Design:** SMA200(1d)-Trendlinie + 2-Close-Bestätigung (V2-2) · **10.000-$-Mindestbewegung (V2-3)** ·
  Zeitzonen-Ausgänge je Risikostufe (V2-8) · AG/EG-Endpunkt-Noten (V2-1) · R-DCA-Jahres-Zufuhr (V2-5).
- **AUSGANG: ABGEBROCHEN + WIDERRUFEN.**
  - **Misserfolg (technisch):** Volllauf 27+ min und abgebrochen — Hotspot `exec_price`-Temp-Arrays
    (inzwischen via gecachtem `mk.exec_t` behoben; v3+ sind event-getrieben).
  - **Verwerfung (NUTZER 2026-11-25, bindend):** **V2-3 (10 k$-Regel) WIDERRUFEN** — „war nur eine Annahme
    von mir … ansonsten unlogisch". → v2 bleibt als registrierter, abgebrochener Experiment-Kandidat (Datenpunkt),
    kein Ergebnis.
- **Erkenntnis (Meta):** **Annahmen des Nutzers, die als Regeln implementiert sind, sind widerrufbar** — das
  System muss sie als *Regel* (widerrufbar) vs. *Kernregel* (Kapital-Disziplin) klar trennen. Diese Trennung
  ist seither im Prompt-/Code-Design explizit (v5b-Prompt: „Kapital-Regeln erzwungen" vs. „keine Markt-Regeln").

### 4.3 v3 — „nur das Modell" (NUTZER-ANWEISUNG 2026-11-25, Erstlauf 2026-11-25)
- **Nutzer-Wortlaut:** „Die Roboter sollen keine Regel haben … nur unser trainiertes Modell. Sie sollen
  SELBST entscheiden, wann sie BTC kaufen oder in USDT tauschen, um später mehr BTC nachzukaufen."
- **Design:** Signal = nur Modell (12h-Bein + amp + dur, kausal, m4-v1.0) · 9 Bots unterscheiden sich NUR über
  Takt × Confidence × Geduld (P-1-konform: Fee-Boden = ökonomisches Minimum, keine Marktregel) · keine Zwillinge.
- **Ergebnis (Faktor vs. 1.000 $):** R-DCA 39,3× (nur dank +9.000 $ Zufuhr — anderer Kapitalplan) · R-B&H 8,4× ·
  **Modell-Bots 1,20×–1,67× (G1-0 1.674 $ an der Spitze)** · R-Zufall 0,43×.
- **Erkenntnisse v3:**
  - **B-1 Geduld gewinnt** (Spalte 0 = Ränge 3–5; Spalte H = Ränge 7–11) — bestätigt die NUTZER-Hypothese
    „hoch = geht zu früh davon aus, es ist zu Ende".
  - **B-2 Modell schlägt Zufall klar** (Reibung = Haupttäter des Zufalls-Tods).
  - **B-3 B&H schlägt die Modell-Bots** — Preis von Verlust-Verbot + Deckel = Abwesenheit in den großen Bullenphasen
    (registrierter Design-Trade-off, kein Bug).
  - **B-4** DCA dominiert nur dank Zufuhr. **B-5** Richtungstreffer solide (G3-0 4/4, G3-H 5/5).
  - **B-6** H≈M in jeder Takt-Gruppe (Schwellen 1×/2× unterscheiden wenig; echte Differenz = Spalte + Takt).

### 4.4 v4 — „Tagesfokus + Blick durch die Zeit" (NUTZER-ANWEISUNG 2026-11-26, Erstlauf 2026-11-26)
- **Nutzer-Kern:** jede Entscheidung muss die höheren Zeitintervalle enthalten · Durchbrüche müssen sich in den
  unteren TFs abbilden · 1m = Signal-Ebene, nicht Entscheidungsebene · Tageskerze = **prozentuale Entscheidung**
  · „Fokus auf die Tagesansicht — Gesamtbild des Charts" + Sinn-Block (feste Menge = die unverwässerbare
  Eigenschaft; Volatilität = operative Nachkauf-Zone).
- **Design:** Entscheidung nur am 1d-Close · Gate `d200_1d > 0` · Multi-TF-Konfluenz-Stacks je Gruppe (5m…12h) ·
  Geduld in Tageskerzen.
- **Ergebnis:** **Alle 9 Bots: exakt 1 Trade (2019), dann 7 Jahre geparkt** (G3-M bester +177,9 $). dd_usdt 0,3–5,5 %,
  dd_btc ~97 %.
- **BEFUND D-1 „Deckel-Totblock":** Re-Entry verlangt GLEICHZEITIG `close ≤ Deckel` UND `d200_1d > 0` UND Modell
  aufwärts — der zulässige Band ist nach einem Ausstieg nur ~4 % breit; jede Crash-Rückkehr liegt unter der
  Tages-MA200 (Veto), jeder Bull-Start über dem Deckel (unmöglich) → **die Regeln schließen den Handlungsraum
  fast vollständig**. Offene Nutzer-Entscheidung A/B/C (Stärke-nur / Deckel-Nachkauf-Pfad / tieferes Band)
  **blieb unbeantwortet** — statt dessen:
- **Verwerfung (NUTZER 2026-11-26, bindend):** das v4-Gate `d200_1d > 0` **ist eine Regel** (gleiche Kategorie
  wie v2-10k) → **WIDERRUFEN**. v4 bleibt Datenpunkt; D-1 liest sich endgültig: **die Regel hat den Roboter
  gekillt, nicht der Markt.**
- **Erkenntnis (Meta):** Der Nutzer korrigiert iterativ, was „Regel" ist — und zieht die Konsequenz selbst.
  Das System dokumentiert beide Seiten (Regel + Widerruf) lückenlos, ohne die Datenpunkte zu löschen.

### 4.5 v5 — „Roboter-Austausch" (NUTZER 2026-11-26) + Prinzipien P-1/P-2/P-3
- **Ausgang:** „im grunde müssen die roboter sich austauschen können. das wäre ein versuch."
- **v5a (mechanisches Forum + Scorecard, 2026-11-26, GRÜN, 26 s):** 113 Entscheidungs-Momente über 8,7 J.;
  alle 9 Bots veröffentlichen Intention/Modell-Lesart/Status; Scorecard = Intention vs. Forward-Kurs (12h/24h).
  **Ergebnis:** G1-0 1.673,64 $ > G3-0 1.624,72 $ > G2-0 1.379,34 $ > … (konsistent mit v3).
  **Kandidat „der es hinbekommt" (P-2): G1-0** (5m-Takt · Schwelle 1,6 % · nur Moves ≥ 7 Tage).
  Das Forum macht sichtbar: **Deckel-Deadlock live** (2018-05-04: 5 Bots wollen kaufen, Deckel blockt) +
  Verlust-Verbot-Blöcke.
- **Misserfolg (technisch, 2026-11-26, behoben):** erster v5a-Lauf > 16 min ohne Ende — **Bug:** die
  Deckel-Blockade-Branch loggte **jede** 5m-Kerze (nach einem Sale: ~402.000 „decision-momente" je G1-Bot)
  → O(n²)-Forum-Loop. Diagnose via `py-spy dump` (Stack → Zeile 179). Fix: Blockade wird nur am **ersten**
  Bar eines Runs geloggt (Flag, Reset bei BUY/SELL) + toter O(n²)-Code entfernt + **Abort-Guard**
  (> 500 Momente je Bot = RuntimeError). Danach: 26 s, 11–28 Momente je Bot.
  **Erkenntnis: Logging-Explosionen sind die typische Stellschraube-Pathologie event-getriebener Engines —
  jeder „Blockade-Zustand" darf max. 1 Event pro Run erzeugen.**

### 4.6 v5b — LLM-vermittelter Austausch (NUTZER 2026-11-26: „LM Studio muss erreichbar sein — wir arbeiten hier damit!")
- **Setup:** LM Studio @ `http://127.0.0.1:1234` · **qwen/qwen3.8-27b** (Reasoning-Modell) · temperature 0 ·
  OpenAI-kompatible API.
- **Design (sequenzielles Forum):** Je Moment sprechen die 9 Bots in fester Reihenfolge; jeder HÖRT die
  Vorgesprochenen (sage + Entscheidung) und entscheidet **unabhängig** (JSON: sage ≤ 15 Wörter, action,
  reason ≤ 8 Wörter). „Das Gehörte ist Kontext, kein Befehl" (kein Herden-Verhalten, P-2). Ausführung =
  identische Engine (Kapital-Regeln erzwungen). Jeder Call wird auditbar geloggt.
- **Misserfolge + Behebungen (Bau, 2026-11-26):**
  1. **F-1 Reasoning-Budget:** ein großer 9-Bots-Gruppen-Call „denkt" 8.000+ Tokens rein (reasoning_tokens
     zählen in max_tokens) → `finish_reason=length`, **leere Antwort** (3×). Behebung: **kleine Einzel-Bot-Calls**
     (~300 reasoning-Tokens, ~3 s/Call) statt eines großen Gruppen-Calls.
  2. **F-2 Persona-Semantik:** „Geduld" wurde vom LLM als **Einstiegs**-Wartezahl missverstanden → Smoke ergab
     18× HOLD (auch bei klarem Kaufsignal). Behebung: Prompt-Semantik fixiert — **Geduld = nur Ausstiegs-Geduld**,
     Schwelle = minimale Restweg-amp. Danach Smoke 2 Momente: **18/18 Calls, 0 Parse-Fails**, korrekte
     Persona-Entscheidungen (H/M kaufen bei amp ≥ Schwelle; Spalte 0: „Restdauer unter 7 Tagen"; im Markt:
     LLM erkennt Verlust-Verbot selbst — „Verkauf unter Break-Even verboten; halte Position").
  3. **F-9 Reasoning-Budget im Volllauf (Wurzel-Ursache, 2026-11-26):** **265/882 (30 %) Original-Calls =
      PARSE-FAIL → HOLD-Fallback** (keine echten LLM-Entscheidungen!): **246× „HTTP Error 400: Bad Request"**
      (transient, Studio-Zustand des Original-Laufs) + ~19× „leere Antwort (`finish_reason=length`)". **Wurzel:**
      qwen3.8-27b erzeugt trotz `thinking:{type:disabled}` **1.000–5.700 reasoning_tokens pro Call** (zählen in
      max_tokens) — Original-Setup max_tokens=3.000 → jeder Call mit > ~3.000 reasoning = **leere Antwort**.
      → F-1 war also nicht primär „großer Gruppen-Call", sondern **max_tokens zu klein für das Thinking-Budget**
      (intermittierend, promptabhängig; der 400-Fehler = zweites, transientes Studio-Problem). Behebung: **D-6
      REPAIR-PASS** — s. unten.
- **LAUF (2026-11-26):** 113 Momente × 9 Bots = **1.017 LLM-Calls**. **ABGEBROCHEN nach 98/113 Momenten
  (882/1.017 Calls, letzter Call 2020-05-15 00:00 UTC)** — Ursache plausibel = WSL-/Maschinen-Reboot
  (kein Prozess; `out/` intakt; Python-Umgebung in `/tmp/opencode/*` mitgelöscht → venv nachgebaut mit
  Freeze-Pins sklearn 1.9.1 / joblib 1.6.0 / numpy 2.5.0). **Kein gültiger Report existierte**
  (report.json/summary.md im Verzeichnis = Smoke-Phase).
- **FORTSETZUNG (2026-11-26, `robo_v5b_resume.py`, D-4 in WP-026 §13.5: Fortsetzen statt Teil-Ergebnis —
  Momente 99–113 (2020-08-26 → 2020-10-10 = Ende des Moment-Grids; danach Halten ohne neue Intentionen) fehlten):**
  Zustand der 9 Bots aus den **882 Audit-Files
  per Engine-Replay** der protokollierten LLM-Aktionen rekonstruiert und **bit-genau verifiziert:
  Prompt-Identität 882/882 + executed-Identität 882/882** (beweist: Modell-Lesart, Bot-Status
  [pos/entry/Deckel] und Forum-Kontext identisch zum Original-Lauf) → Momente 99–113 mit identischer
  Prompt-Konstruktion + Engine gelaufen (Call-Nummerierung fortgesetzt `c0883…c1017`); 882 Original-Calls
  unangetastet. OUT: `forum_v5b/{report.json, summary.md, forum.json (113), calls/}` (Manifest mit
  Split-Hinweis). **Erkenntnis: Ein LLM-Forum-Lauf ist über seine Call-Audits vollständig rekonstruierbar —
  Audit-Granularität (Prompt + Antwort + Execution je Call) macht lange Läufe reboot-sicher.**
- **REPAIR + FINAL (2026-11-26, D-6, `robo_v5b_repair.py`, 1.326 s):** 270/274 fehlgeschlagene Calls repariert
  (max_tokens=16.384, ≤4 Retries; Audit `calls/repaired/`, Originals unangetastet) · **4 verbleibend**
  (HOLD-Fallback: `c0686`/`c0704`/`c0812` = G1-M, `c0880` = G3-H — „leere Antwort" trotz 16.384 Budget,
  reasoning-dominant → Modell-Quirk, kein Budget-Problem) · **Voll-Replay 1: executed-Identität 1017/1017 ✅**
  (Engine + Zustand + Sequenz exakt rekonstruiert). FINAL: `forum_v5b/{report.json (Repair-Provenanz),
  summary.md, forum.json (113, repaired-Flags), calls/}`.
- **ERGEBNIS FINAL (repariert · Score = End-USDT · Fenster 2018-03-11 → 2026-11-11):**

  | Rang | Bot | End-USDT | Trades | v3 (Mechanik) | Δ v5b−v3 |
  |---|---|---|---|---|---|
  | 1 | G1-M | **12 927,93** | 9 | 1 284,56 | +11 643 |
  | 2 | G2-0 | 12 016,83 | 11 | 1 379,34 | +10 637 |
  | 2 | G3-0 | 12 016,83 | 11 | 1 624,72 | +10 392 |
  | 4–8 | G1-H · G2-H · G2-M · G3-H · G3-M | **je 11 794,81** | je 11 | 1 202–1 285 | +10 462…+10 593 |
  | 9 | G1-0 | **1 039,61** | 6 | 1 673,64 | **−634** |

  **B&H-Referenz (korrigiert):** Fensterstart 2018-03-11 (8.764 $) → 2026-11-11 (73.924 $) = **8,4× = 8.417 $**
  (konsistent v1/v3). ⚠ `c1[0]` (4.261 $) = Warmup 2017-08, kein Fensterstart.
- **BEFUNDE (I-7, ehrlich — Details WP-026 §13.6.3):**
  - **B-1 ROLLEN-TAUSCH durch den Repair:** Pre-Repair (HOLD-Fallbacks) = G1-0 gewinnt (10 298 $);
    Post-Repair (echte LLM-Entscheidungen) = G1-M gewinnt, G1-0 letzter — G1-0s fehlgeschlagene Calls waren
    HOLD und **verhinderten seinen SELL** (blieb LONG); Repair → echte Entscheidung = SELL → FLAT.
    **Der „G1-0-Gewinn" war ein HOLD-Fallback-Artefakt, kein LLM-Signal.**
  - **B-2 ENDWERT = FINALPOSITION, nicht Trade-Qualität:** Alle 9 Bots handelten nur 2018–2020, dann Halten.
    8 Bots endeten LONG (Finaleinstieg 2020 @ 6.372–7.060, halten in den 2020→2026-Bull: 11,6×); G1-0 endete
    FLAT (SELL @ 7.726). Der dominante Faktor ist die **Seite der Finalposition** gegenüber einem einzelnen
    11,6×-Bull — nicht die Handelsleistung.
  - **B-3 HERDEN-VERHALTEN:** 5 von 9 Bots handelten **bit-identisch** (11 Trades, gleiche Zeitpunkte/Kurse,
    exakt 11.794,81 $) — trotz „Kontext, kein Befehl"-Prompt und unterschiedlicher Takt/Confidence.
    **Das LLM-Forum konvergiert → P-2 („Annäherungen an den einen") ist im Forum nicht erreichbar.**
  - **B-4 nominal über B&H, aber Entry-Timing, kein Edge:** Die 8 LONG-Bots schlagen B&H nur, weil ihr
    Finaleinstieg ~20–25 % unter dem Fensterstart liegt.
  - **B-5 GEWINNER NICHT ROBUST:** Der Gewinner kippt komplett mit dem Repair-Zustand (G1-0 ↔ G1-M); der
    Post-Repair-Gewinner G1-M hat 3 seiner Fehl-Calls noch als HOLD-Fallback. **Ein artefaktfreier, stabiler
    „der-es-hinbekommt"-Bot existiert nicht.**
- **ANTWORT P-3 (WP-026 §13.6.4): Nein — nicht robust.** Nominal liegen die v5b-Bots über v3 (1.200–1.674 $)
  und B&H (8.417 $), aber das ist ein **Single-Factor-Ergebnis** (Finalposition vs. 11,6×-Bull), dominiert von
  **Infrastruktur-Artefakten** (HOLD-Fallback/Repair), mit **5/9 bit-identischen Bots**. → **P-3 ist NICHT
  operationalisierbar** (kein stabiler Gewinner → kein Trainings-Target). Der konsistenteste Mechanik-Gewinner
  (G1-0, v3+v5a) verliert im reparierten v5b sogar.
- **NUTZER-ENTSCHEIDUNG (2026-11-26, bindend):** **(a) v5b als Datenpunkt akzeptieren + Design-Runde v5c.**
  → v5c-Design in WP-026 §14: **V5C-1** Score-Reförm (S1 realisierter Netto-Cycle-P&L primär · S2
  Finalposition-Tie-Breaker · S3 End-USDT Referenz — Finalposition-neutral) · **V5C-2 Herden-Kontrolle**
  (OPEN vs. BLIND-Run: misst den Herden-Effekt + beantwortet P-3 direkt: LLM vs. Mechanik, Forum vs. kein Forum)
  · **V5C-3 No-Fallback** (PARSE-FAIL → Moment INVALID, nie stiller HOLD; 100 %-Valität) · **V5C-4
  Stabilitäts-Filter** (optional: 2/3-Top-3 über 3 Läufe) · **V5C-5 Fenster-Validierung** (optional, Phase 2:
  2020-01→2026-11 + 2021-01→2026-11, Top-3-Overlap ≥ 2 = robuster P-3-Kandidat). D-37-Registrierung WP-026
  §14.4 — **Start erst nach NUTZER-GO**. **Bis dahin: kein v1.1/
  Trainings-Target aus v5b ableiten (P-3 pausiert).**
- **NUTZER-GO (2026-11-26 ≈17:45, bindend):** Phase A startet — Runner `robo_v5c.py` (V5C-1/2/3;
  Self-Tests 11/11; Smoke OPEN/BLIND grün mit 0 INVALID; Momente-Grid 113 = v5b-identisch;
  **LM_BASE = `127.0.0.1:1234`** — `127.0.0.1` seit 26.11. abends nicht mehr geroutet, Adresswechsel
  dokumentiert WP-026 §15). Auswertung: S1/S2/S3 je Lauf · OPEN-vs-BLIND (Herden-Effekt) ·
  BLIND-vs-v3 (LLM-Effekt) → **FAZIT P-3-Befähigung (ja/nein + Beleg)**.
- **PHASE A ERGEBNIS (2026-11-27, WP-026 §16; beide Läufe 1.017 Calls / 113 Momente, 0 Abbrüche):**
  **OPEN** 16 INVALID (1,57 %, 11× G1-M) · **BLIND** 13 INVALID (1,28 %) — V5C-3 live korrekt (0 stille HOLDs).
  **C-1 LLM-Effekt positiv: 9/9** (BLIND vs. v3, S3-Basis: H/M +19 %…+68 %; 0er Finalposition-dominiert) ·
  **C-2 Herden-Effekt = KONVERGENZ, kein Mehrwert:** OPEN 3 Pfade (5+3 identisch) vs. BLIND 6 Pfade;
  Forum kostete dem BLIND-Sieger G2-H −570,41 $ S1; 3/9 forum-invariant (lage-getrieben) ·
  **C-3 Gewinner NICHT robust** (BLIND-Sieger = OPEN-Mittelfeld; OPEN-Spitze = 3-fach identische 0-Familie) ·
  **C-4 Score-Reförm wirksam:** S3-8,8×-Abstand = Finalposition, S1-Abstand nur 1,86× (B-2 jetzt quantifiziert) ·
  **C-5 INVALID-Kosten klein + ausgewiesen** (G1-M: −52,90 $ S1 bei 11 INVALID).
  **FAZIT P-3: LLM schlägt Mechanik (JA, 9/9) — aber der AUSTAUSCH schlägt kein Austausch (NEIN, er
  homogenisiert) → P-3 NICHT operationalisierbar (artefaktfrei bestätigt) → kein Trainings-Target aus
  Robo-Gewinnern; TPF-2b bleibt BLOCKED, P-3 bleibt PAUSIERT; Phase B/C-Vorschlag: nicht ausführen.**
- **Offene Frage (P-3):** Schlägt der Austausch (LLM) die Mechanik (v3)? Der Gewinner (wer auch immer)
  definiert den Trainings-Target der nächsten Modell-Runde. → **Beantwortet 2026-11-26: nein, nicht robust
  (s. oben) — P-3 pausiert bis zur Nutzer-Entscheidung.**

## 5. Verwerfungs-Register (was zurückgenommen wurde — und warum)

| # | Was | Wer | Wann | Warum | Status |
|---|---|---|---|---|---|
| W-1 | v2-V2-3 „10.000-$-Mindestbewegung" | NUTZER | 2026-11-25 | „war nur eine Annahme … ansonsten unlogisch" | **Widerrufen**; v2 = abgebrochener Datenpunkt |
| W-2 | v4-Gate `d200_1d > 0` (Tages-Veto) | NUTZER | 2026-11-26 | „ist eine Regel" (Kategorie W-1); P-1 | **Widerrufen**; v4 = Datenpunkt (D-1 liest sich: die Regel killte den Bot) |
| W-3 | v1-Dosen-Semantik (Risiko = Positionsgröße) | NUTZER (Runde 5) | 2026-11-25 | erzeugte kein eigenes Verhalten (bit-identische Zeitpunkte) | **Ersetzt** durch V2-8/Persönlichkeiten: Risiko = Geduld/Zeithorizont |
| W-4 | v5a-Blockade-Logging je Kerze | AGENT (Bug) | 2026-11-26 | Log-Explosion 402k Momente → O(n²)-Hang | **Fixiert** (1 Event/Run + Abort-Guard) |
| W-5 | v5b-Gruppen-Call (9 Bots, 1 LLM-Call) | AGENT (Design) | 2026-11-26 | Reasoning-Budget erschöpft → leere Antwort (F-1) | **Ersetzt** durch sequenzielle Einzel-Bot-Calls |
| W-6 | v5b-Prompt „Geduld" ohne Semantik | AGENT (Design) | 2026-11-26 | LLM las Geduld als Einstiegswarten → 18× HOLD (F-2) | **Fixiert** (Geduld = Ausstiegs-Geduld) |
| W-7 | v5b max_tokens=3.000 (zu klein für Thinking-Budget) | AGENT (Design) | 2026-11-26 | 265/882 (30 %) Calls = PARSE-FAIL→HOLD-Fallback (F-9; reasoning 1.000–5.700 Tokens/Call) | **Fixiert** (max_tokens=16.384 + ≤4 Retries; D-6-Repair-PASS 270/274; 4 verbleibend = Modell-Quirk) |

## 6. Erkenntnis-Register (was wir wissen — mit Beleg)

| # | Erkenntnis | Beleg |
|---|---|---|
| E-1 | **Geduld schlägt Reaktivität** (gleiche Modelle, gleiche Daten) | v3: Spalte 0 = Ränge 3–5 vs. H = 7–11; v4: G3-M +177,9 vs. G3-H +60,8; v5a: G1-0 gewinnt |
| E-2 | **Das Modell trägt Information über Simple-Regeln hinaus** | v1: Modell-Bots 3,5× ihre Regel-Zwillinge |
| E-3 | **Aber: kein aktiver Bot schlägt DCA/B&H** (1 BTC-Historie, I-7) | v1: DCA 13.143 $ / B&H 8.417 $ vs. ≤ 7.705 $ |
| E-4 | **Deckel + Verlust-Verbot = strukturelle Aussperrung in einem nie-zurückkommenden Bull** | v1-E-v1-1 · v4/D-1 · v5a-Forum (2018-05-04 live) |
| E-5 | **Peak-Treffer braucht Zufalls-Baseline** (sonst belohnt man Glück) | v1: R-Zufall traf 2021 + 2025/26 als Einziger |
| E-6 | **Gebühren sind der Haupt-Töter von Handelsfrequenz** (Reibung > Signal) | v1: R-Zufall −57 % (447 $ Fees) · v3: B-2 |
| E-7 | **LLM-Reasoning-Budget ist eine harte Größe** (reasoning zählt in max_tokens) | v5b/F-1 (8.000 Tokens → leere Antwort; 300 → sauber) |
| E-8 | **LLM-Personen brauchen explizite Semantik** (implizite Bedeutung ≠ gleiche Bedeutung) | v5b/F-2 (Geduld-Semantik-Fix → exakt v3-konforme Entscheidungen) |
| E-9 | **Der LLM kann Kapital-Regeln internalisieren** (Verlust-Verbot wird selbst argumentiert, nicht nur erzwungen) | v5b-Smoke-Transkripte |
| E-10 | **Meta: „Regel" ist ein Nutzer-Status, kein technischer** — dieselbe Zeile Code wird vom Nutzer zwischen „Annahme" (widerrufbar) und „Kernregel" (Kapital-Disziplin) hin- und hergerückt; das System muss die Trennung halten und beide Versionen dokumentieren | W-1, W-2, W-3 |
| E-11 | **Das LLM-Forum konvergiert — Persönlichkeiten kollabieren** (trotz „Kontext, kein Befehl" + unterschiedlichem Takt/Confidence) → P-2 („Annäherungen an den einen") ist im Forum **nicht erreichbar**, die Bots werden zum einen | v5b/B-3 (5/9 bit-identisch, exakt 11.794,81 $) |
| E-12 | **Endwert = Finalposition, nicht Trade-Qualität** — in einem einzelnen Bull-Fenster dominiert die Seite der Finalposition (LONG/FLAT vs. 11,6×); nominale B&H-Überschreitung = Entry-Timing, kein Edge | v5b/B-2, B-4 |
| E-13 | **Infrastruktur-Artefakte kippen den Gewinner** (HOLD-Fallback/Repair: G1-0 ↔ G1-M) — ohne artefaktfreien, stabilen Lauf ist ein „der-es-hinbekommt"-Bot (P-2) **nicht lesbar**; ein einzelnes Forum-Ergebnis ist kein Beweismittel | v5b/B-1, B-5, F-9/W-7 |
| E-14 | **Ein LLM-Lauf ist über Call-Audits vollständig rekonstruierbar und reparierbar** — Prompt+Antwort+Execution je Call (bit-exaktes Replay, executed-Identität 1017/1017) erlaubt Reboot-Fortsetzung (D-4) und Reparatur fehlgeschlagener Calls unter veränderter Konfiguration (D-6) mit Originals intakt | v5b-Resume + Repair-PASS (2026-11-26) |
| E-15 | **Konsens der 6 Frontier-Stimmen (5 Antworten + Claude-Meta, Punkt-für-Punkt verifiziert):** der härteste Einwand trifft 5/5 — wir maßen den **Modus eines 27B-Backbones auf vorverdichtetem 12h-Input ohne Payoff-Feedback**, keine ökonomische Herde · Pionier-Score nur aus BLIND (5/5) · P-3 tot (5/5) · D-38-Replikation (4/5) | WP-032 §3.1b + §4 (2026-11-27) |
| E-16 | **Das Forum erzeugt einen MODUS, keinen Mittelwert** — ein Mittelwert verwässert Minderheiten-Info, der Modus löscht sie → H-1 präzisiert überlebensfähig: „**Austausch verwandelt eine Verteilung in einen Punkt**" | WP-032 §5.1 (2026-11-27) |
| E-17 | **D-38 war rückwärtsgewandte Kalibrierung, kein Live-Intuition-Test:** voller sichtbarer Ausschnitt („Ende aus deiner Sicht" + „Klick auf die sichtbare Extrem-Bar"), #19–#32 nicht blind (WP-013) → die 83 % messen Einklang Auge ↔ 3σ-Skala (Register: „über dem **Null-Modell**", NICHT „über der Automatik" — Brief-H-3 gescopet; Zahlen unverändert) | WP-032 §5.3 (2026-11-27) |
| E-18 | **H-2 („Erfolge werden übernommen") ist ohne Payoff-Feedback im Protokoll untestbar, und Persönlichkeit emergiert nur mit Gedächtnis** — ein zustandsloser Call hat keine Persönlichkeit, nur Sampling-Rauschen; ein persistentes Bot-Tagebuch (eigene Entscheidungen + Ausgänge) schließt beide Lücken | WP-033 §3.2 (2026-11-27) |

## 7. Stand + offene Fragen (2026-11-26, nach v5b-FINAL)

- **FERTIG:** v5b-FINAL (Repair 270/274, Replay 1017/1017) + Ergebnis + Befund B-1…B-5 + **P-3-Antwort: nein,
  nicht robust** (WP-026 §13.6).
- **PAUSIERT (P-3):** Trainings-Target aus v5b ableiten — **BLOCKED auf einen stabilen Gewinner** (E-13);
  TPF-Register: TPF-2b (v1.1-Brücke mit Gewinner-Lesart) blockiert, TPF-2a (Fee-Sens. 0,2 %) möglich, aber bei
  6–11 Trades/Bot + Position-Dominanz wenig aussagekräftig.
- **NUTZER-ENTSCHEIDUNG ERFORDERLICH (nächstes Gate):** (a) v5b als Datenpunkt akzeptieren + **Design-Runde**
  (Anti-Herden-Prompt / Multi-Seed / Fenster-Variation / Finalposition-neutraler Score) · (b) Fee-Sens. 0,2 % +
  Akzeptanz „kein robuster Edge im Labor" · (c) anderer Bewertungs-Maßstab.
- **Offen (Register):** v1.1-Brücke „bis heute" (M2-Verlängerung über Shadow-Daten, für alle Bots gleich —
  ohne Gewinner-Lesart) · Site-Story (I-7-Disclaimer, jetzt mit vollständiger Kette v1…v5b inkl. F-9/Repair) ·
  Q-Agent-Ergebnisse (wenn v5b-Transkripte zeigen, was das LLM zum Modell sagt — Transkripte stehen) ·
  WP-026-Close (Max-5, nach Nutzer-Entscheidung).

### 7.1 Stand 2026-11-27 (nach Agent-Brief-Runde + Regel-Audit + v6-FREI)

- **Agent-Brief-Runde ABGESCHLOSSEN:** 5/5 Antworten (Claude/Gemini/ChatGPT/Grok/Mistral) + Claude-Meta-Synthese,
  Punkt-für-Punkt verifiziert (WP-032, closed; WP-031, closed).
- **P-3 = ENDGÜLTIG BEENDET** (vorher „pausiert"): Nutzer-Entscheidung im Regel-Audit — kein Turnier, kein
  Gewinner-Target; „wir schauen, wer am Ende das meiste Kapital hat, wo die Gains und Margen am besten sind".
- **NUTZER-PIVOT (bindend):** die Maschine entscheidet, die Persönlichkeit emergiert (persistentes Bot-Tagebuch),
  der Mensch prüft nur die Ergebnisse. Verlust-Verbot = OBERSTE Regel (nie bei Verlust verkaufen/parken;
  „deutlicher Gewinn" = klar über 0,4 % RT, Höhe = Bot-Entscheidung); weder Hebel noch Hochrisiko.
- **v6-FREI registriert (WP-033 v2):** 9 × qwen3.8-27b lokal (LM Studio `127.0.0.1:1234`, verifiziert),
  freie Entscheidungen ohne verordnete Persönlichkeiten (Regel-Audit: 1/3/5/6/19a gestrichen; 2/4 geändert —
  Selbstwahl des Wiedersehens + Call-Budget · Input + ATH-Distanz/Drawdown/Monatsblick), Maskierungs-Kontrolle
  gegen Trainings-Vorwissen, Stichtag-Audit vs. B&H/DCA/Zufall/Seeds; Fragen F1–F5; Gates G1'–G5.
- **D-38-Scoping (Record-Korrektur):** rückwärtsgewandte Kalibrierung, kein Live-Intuition-Beleg (E-17);
  Brief-H-3 gescopet — Zahlen unverändert. Tagebuch-Kapitel (G5) trägt das Scoping mit.
- **Offen:** G1' = Nutzer-Entscheidungen D-V6-2 (Tagebuch-Inhalt) · D-V6-4 (Maskierungs-Arm) · D-V6-6 (Seeds) ·
  D-V6-7 (Re-Entry sofort) → G2 Orchestrator-Umbau → G3 Läufe → G4 Audit → G5 Tagebuch.

## 8. Artefakt-Karte

| Was | Wo |
|---|---|
| Sessions-Akte (Wortlaut, Tabellen, file_protocol) | TPF `WORKING/WORKPAPER/WP-2026-11-23-SPEC-TPF-robo-trader-testcase-1000-usd.md` (WP-026, §6a–§13) |
| Engine + Versionen | TPF `WORKING/TOOLS/robo/` — `robo_sim.py` (Kern: Market/Account/exec_t) · `robo_v3.py` · `robo_v4.py` · `robo_v5_forum.py` (v5a) · `robo_v5b_llm.py` (v5b) · `robo_v5b_resume.py` (v5b-Fortführung: Replay-Verifikation + Rest-Momente, 2026-11-26) · `robo_v5b_repair.py` (D-6: Repair 270/274 + Voll-Replay 1017/1017 + FINAL-Report, 2026-11-26) · `robo_viewer.py` |
| Ergebnisse | TPF `out/robo/` — v1: `robo_report_v1.json` + `peak_treffer_v1.json` · v3: `robo_report_v3.json` + `decisions_v3/` · v4: `robo_report_v4.json` + `decisions_v4/` · v5a: `forum_v5/forum.md` + `forum_v5/forum.json` · **v5b: `forum_v5b/{report.json, summary.md, forum.json, calls/*.json}`** |
| LLM-Setup | LM Studio `http://127.0.0.1:1234` · Modell `qwen/qwen3.8-27b` (Reasoning; `thinking`-Erweiterung akzeptiert, Budget über max_tokens) |
| Modell | m4-v1.0 (Freeze af72229d…, `out/m4_model/m4_freeze.json`) |
| LTM/Diary | ROOT `WORKING/MEMORY/ltm-index.md` (#86 ff.) + ROOT `WORKING/DIARY/2026-11.md` (D-5) |

## 9. v6-FREI — Ergebnis (2026-11-29, WP-033 §11; I-7)

54 Instanzen (9 freie Bots F1–F9 × 3 Seeds × 2 Arme natural/masked), 9.180 Calls, 3 INVALID (0,03 %), jede Antwort auditiert (`out/robo/v6_frei/`). **F1 negativ:** Within-Bot-(Seed-)CV > Between-Bot-CV in beiden Armen — keine seed-stabilen Handschriften; masked halbiert die Streue. **F5:** 54/54 über Zufall-min, 43/54 über Zufall-max — kein Bot-Ø über B&H (8.432 $) oder DCA (13.166 $). **Kreuzvergleich: 8/9 Bots besser ohne Datum/Preis-Anker** (explorativ p ≈ 0,039, Ø Δ +1.324 $) — Trainings-Vorwissen bremst. **Budget = dominante Achse:** alle 54 frieren nach 170 Calls ein (ø Wiedersehen 122 h → 1,5–3,0 Jahre Fenster-Abdeckung); der Stichtags-Vergleich misst Freeze-Position × Fensterende. **F2 gemischt** (38/54 verbessert) · **F4:** deklarierte Floors Median 5 %, realisiert 7,6–28,4 % — die Bots halten ihre Linie freiwillig ein.

## Änderungshistorie

| Datum | Änderung |
|---|---|
| 2026-11-26 | Erstfassung (v1…v5b-Lauflauf; Verwerfungs-Register W-1…W-6; Erkenntnis-Register E-1…E-10) |
| 2026-11-26 | §4.6: v5b-Abbruch (98/113) + Fortsetzung via `robo_v5b_resume.py` (Replay-Verifikation 882/882) + Reboot-/venv-Befund; §7/§8 + Status-Zeile angepasst (Ergebnis folgt) |
| 2026-11-26 | **v5b-FINAL + TPF-1-Fazit:** §4.6: F-9 (Wurzel-Ursache, 265/882 PARSE-FAIL) + D-6-Repair (270/274, Replay 1017/1017) + ERGEBNIS (G1-M 12.927,93 $ … G1-0 1.039,61 $) + Befund B-1…B-5 + P-3-Antwort (nein, nicht robust) + NUTZER-ENTSCHEIDUNG (a/b/c) · §5: W-7 (max_tokens) · §6: E-11…E-14 (Herden-Konvergenz · Finalposition-Dominanz · Artefakt-kippender Gewinner · Audit-Reparierbarkeit) · §7: P-3 PAUSIERT, TPF-2b BLOCKED · §8: `robo_v5b_repair.py` · Status-Zeile: v5b-FINAL |
| 2026-11-27 | **Agent-Brief-Runde + v6-FREI:** Status-Header (Runde 2026-11-27) · §6: E-15…E-18 (Frontier-Konsens 5/5 · Forum = Modus, nicht Mittelwert · D-38-Faktcheck/Scoping · Gedächtnis = Bedingung für emergente Persönlichkeit) · §7.1: Stand 2026-11-27 — **P-3 ENDGÜLTIG BEENDET** (Nutzer: kein Turnier, Kapital am Stichtag) · NUTZER-PIVOT + Regel-Audit (27 Regeln) · v6-FREI = WP-033 v2 (freie Bots mit Gedächtnis, G1'–G5) |
| 2026-11-29 | **v6-FREI G3+G4 (WP-033):** 54/54 Instanzen (9.180 Calls, 3 INVALID) · FAZIT §9 (F5 Zufall klar geschlagen, 11/54 über B&H · 8/9 besser masked = Trainings-Vorwissen bremst · F1 negativ) · Audit-Artefakte `out/robo/v6_frei/audit_g4.{json,md}` |
