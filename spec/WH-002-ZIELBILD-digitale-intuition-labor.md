# WH-002 — Digitale Intuition: Zielbild & Labor (Strang 3, TPF)

> **Status: verbindliches Zielbild (v1.1, 2026-11-23)** — Quelle: Nutzer-Vision 2026-11-22 („ein Modell, das digitale Intuition entwickelt — das Abschätzen der Zukunft; ein Agent, der eigene Berechnungen macht und je nach eingestelltem Risiko eigenständig bewertet, wann was umschlägt"; dazu Website/Wiki-Dokumentation des gesamten Weges, Veröffentlichung über GitHub + Hugging Face, privates Labor für weitere Trainingsdaten und Modell-Weiterentwicklung).
> **Verhältnis zu WH-001:** WH-001 = verbindliche Spezifikation der Ebenen 2–3 (Trainingsengine, Prognosemodell) und aller Daten-/Test-Disziplinen. **WH-002 = Zielbild** (Ebene 4 + Labor + Publikation); es erbt jede Regel aus WH-001 §4.8 (D-41…D-49+a) und aus §4 (D-1…D-52). Bei Konflikt gilt WH-001.

---

## 1. Zielbild „Digitale Intuition"

Ein Bauchgefühl besteht aus drei Fähigkeiten: **es schätzt, es weiß wie sicher es sich ist, es kennt den Kontext.** Die maschinelle Entsprechung — ohne Bauch — heißt hier **Digitale Intuition**:

| Bauchgefühl | Maschinelle Entsprechung | Stand 2026-11-22 |
|---|---|---|
| „Da kippt etwas" | **Kalibrierte Verteilungen** für Restweg/Restdauer je Skala (kein Punktwert) | Zielgrößen definiert (WH-001 §4.6); In-Sample-Gains messbar, OOS schwach (I-7) |
| „Wie sicher bin ich mir?" | **Abdeckung/Calibration** (Pinball + Abdeckung je Jahr/Regime = Unsicherheitsband) | als Metrik etabliert (WP-014/015) |
| „In welcher Phase sind wir?" | **Multi-TF-Zustandsvektor** + Regime-Features (Dominanz/Breite/Makro) | 388 Features (M2 ✅); Makro geplant (D-48) |
| „Wie viel Risiko wage ich?" | **Risiko-Dosis des Agenten** — der Agent wählt, welches Quantil ihn leitet (p50 vs. p90), je Risikoeinstellung | Ebene 4, offen |
| **Das menschliche Bauchgefühl des Nutzers** | **D-38-Markierungen** — 32 Läufe, Lift bis 14× (12h) — die menschliche Intuition ist bereits **digitalisiert, kalibriert und als einmalige Referenz abgeschlossen** | ✅ WP-012/013 |

**Grundsatz:** Digitale Intuition ist **verdient oder sie ist keine** — jede Behauptung braucht präregistrierte Tests, Dual-Null und ehrliche FAZITs (I-7, D-37). Der Unterschied zwischen Intuition und Fantasterei ist die Kalibrierung; deshalb ist die Ehrlichkeitskultur des Projekts (5 Review-Runden, Defekt-Korrekturen, OOS-Verbrauch offengelegt) **Bestandteil des Produkts**, nicht Beiwerk.

**Erzählkern (für Website/Modell-Cards):** Der Nutzer hat sein menschliches Bauchgefühl in Zahlen gegossen (D-38) → die Trainingsengine lernt es nach → der Agent liest es → digitale Intuition.

---

## 2. Architektur: 4 Ebenen (erweitert D-2)

| Ebene | Was | Wo |
|---|---|---|
| **1 · Beobachtungsmodell** | Nutzer-Erfahrung: Tanzen, Verdichtung, Ausbruch, Fächer, Winkel — mathematisch beschreibbar gemacht | WH-001 §2 |
| **2 · Trainingsengine** | Daten (M1), Feature-Engine (M2), Labels (Phase C), Tests (M3, Kaskade, Phasen D/E) — **WH-001** | TPF-Root |
| **3 · Prognosemodell** | Kalibrierte Quantil-Verteilungen für Restweg/Restdauer je Skala; **eingefroren, SHA-signiert** (D-45a Stufe b) | M4-Nachfolger |
| **4 · Agent-Layer (neu, WH-002)** | Agent(en), die (a) den Zustandsvektor **selbst lesen und eigene Berechnungen** ausführen (MA-Werte, Abstände, Verdichtung, Fächer), (b) die Modell-Verteilungen **kontextualisieren** (Regime), (c) mit **eingestellter Risiko-Dosis** bewerten, **wann/wahrscheinlich was umschlägt** (Kipp-Wahrscheinlichkeiten je Phase), (d) jede Aussage mit **Intervall + Calibration-Quelle** belegen | Zielbild; Prototyp NACH OOS 2027 |

- **F-1 bleibt parkiert** („Paper-Bot steht jetzt nicht zur Debatte") — die Agent-Ebene ist das Zielbild *hinter* F-1, keine Freigabe zum Handel. Alle Agent-Ausgaben sind **Analyse-/Bewertungs-Ausgaben**, keine Signale.
- Die Agent-Ebene erbt die Leakage-Disziplin: Agent-Wissen bei t = nur abgeschlossene Kerzen + eingefrorenes Modell + Regime-Features mit Lag (D-4, D-48).

---

## 3. Das private Labor

**Das Monorepo (AAMS-Roots) ist das Labor.** Labor = nicht nur Infrastruktur, sondern der **Ideen-Takt**:

> **Idee → präregistrierte Testfamilie (D-37) → Lauf (deterministisch, Self-Tests) → Record (WP → WH → LTM → Diary) → ggf. Defekt-Korrekturen (nie Varianten-Jagd)**

| Instrument | Status |
|---|---|
| Datenbasis M1 (2 Assets × 9 TFs, SHA-signiert) | ✅ |
| Feature-Engine M2 (388, kausal, verifiziert) | ✅ |
| Label-/Test-Pipeline (M3, Kaskade, Phase C/D/E, Dual-Null) | ✅ |
| **Live-Shadow-Collector (OOS 2027)** — 2 Assets, ab 2026-11-22 | ✅ läuft (WP-020 §4) |
| 3. Asset (D-45a: PAXG-Track + 1 gering korreliertes Krypto-Asset via Selektionsregel) | ⏳ WP-020 §6 |
| Volle Klines + Datenprodukt-Freeze v1.0 (D-47) | ⏳ |
| Makro-/Breite-Features (D-48) + Funding/OI (D-49) | ⏳ |
| **Neue Instrumente (WH-002-Prozess):** jede neue Idee = eigener Labor-Auftrag mit eigener Testfamilie; Modell-Verbesserung = neue gezählte Zelle gegen dieselben Grundlinien (kausales M0 → M0+) — nie „mal eben dran gefummelt" | Prozess |

---

## 4. Dokumentations- & Publikations-Architektur

**Prinzip: eine Quelle, viele Ansichten.** AAMS (`WORKING/` = WHITEPAPER + WORKPAPER-INDEX + LTM + DIARY + Reports) ist die **einzige Wahrheit**; die Website ist **generierte Ansicht** (kein handgeschriebenes Parallel-Wiki — zwei Wahrheiten wären der Tod der Dokumentation).

| Schicht | Inhalt | Technik |
|---|---|---|
| **site/** (dieser Root) | Static-Site-Grundgerüst (deutsch): Story-Seiten (handgeschrieben, wenige) + **generierte Seiten** aus WH-001/WH-002/WP-INDEX/LTM (Build-Skript in `WORKING/TOOLS/site/`) | MkDocs Material; Build-Output nach `out/site_build/` (gitignored) |
| **GitHub (später)** | Repo = Code + Docs + Site → **GitHub Pages** als öffentliches Wiki; Issues = Labor-Ideen-Takt | Branch-Protection, keine Secrets (AAMS-Secrets-Policy) |
| **Hugging Face (später)** | **Modell-Card** (digitale Intuition: Eingaben = Zustandsvektor, Ausgaben = Quantile + Calibration; bekannte Grenzen aus I-7 offen ausgewiesen) + **Dataset-Card** (M1/M2-Herleitung, SHA, Felder) + evtl. **Space** (D-38-Markierungswerkzeug als Demo) | erst nach erstem Freeze v1.0 |
| **Was veröffentlicht wird** | **Feature-Pipelines + Herleitungen + Manifeste (SHA) + ehrliche FAZITs** — **keine Roh-Kursdaten-Dumps** (Binance-Vision/DefiLlama-Nutzungsbedingungen; Download-Skripte statt Daten) · **v1.1-Präzisierung (Nutzer, 2026-11-23):** „Roh-Dumps" = **1m-Voll-Klines und alle 9 TFs (Volumen-Größenordnung GB)** — die kommen NICHT ins Netz, nur als Download-Skripte + SHA. **Aggregierte Demo-Fenster (1h/4h/1d, Showcase-Größe ≤ ~50 MB) sind im Kontext von Space/Dataset ausdrücklich erlaubt** (Binance-Daten sind öffentlich; Anliegen der Regel = Nutzungsbedingungen + kein GB-Dump — bleibt unberührt). Voll-Freeze-Veröffentlichung = separater Nutzer-Gate | reproduzierbar durch SHA + deterministische Pipelines |
| **Disclaimer** | Alle Ausgaben = Forschung/Analyse, **keine Anlageberatung**; OOS-Stärken offen ausgewiesen | auf jeder Seite |

**Phasen:** P0 (jetzt) Site-Grundgerüst + WH-002 · P1 Build-Pipeline (generierte Seiten) · P2 GitHub + Pages · P3 HF-Cards nach erstem Modell-Freeze · P4 Agent-Prototyp nach OOS-2027-Füllung.

---

## 5. Verhältnis zu anderen Dokumenten

- **WH-001 (TPF):** Spezifikation Ebenen 1–3 + alle Daten-/Test-Regeln — WH-002 erbt alles, ändert nichts.
- **Eltern WH-003 (System):** Strang 3 = „der eigene ausgearbeitete Ansatz" — WH-002 ist die Zielbild-Verankerung dieses Strangs.
- **F-1 / D-9 / D-21 / D-37 / D-45a:** unverändert; die Agent-Ebene startet erst nach Modell-Freeze + OOS-2027-Daten.
- **WP-018 §2.6 (L-8 Lehr-/LLM-Schicht):** die Agent-Ebene ist der Konsument der Lehr-Schicht (Agent lernt „Zustände lesen + selbst rechnen" aus den auto-generierten QA-Daten).

## 6. Änderungshistorie

| Version | Datum | Änderung |
|---|---|---|
| v1.1 | 2026-11-23 | **Publikations-Regel präzisiert (Nutzer-Entscheid „ich stimme dir zu keine roh-dumps" = Variante b, WP-025 §7.5):** „Keine Roh-Dumps" = keine 1m-Voll-Klines/9-TF-GB-Größe (nur Download-Skripte + SHA) · **aggregierte Demo-Fenster (1h/4h/1d, ≤ ~50 MB) im Space/Dataset-Kontext erlaubt** · Voll-Freeze = separater Nutzer-Gate · Erste Umsetzung: Space „tpf-zustands-explorer" (öffentlich, STATIC) + Dataset „tpf-trainingsdaten-v1" (Slice v1, 18,2 MB) — Details WP-025 |
| v1.0 | 2026-11-22 | Erstes Zielbild: Digitale Intuition (Definition + Erzählkern) · 4. Ebene Agent-Layer · Labor-Konzept (Ideen-Takt) · Doku-/Publikations-Architektur (generierte Site, GitHub/HF-Schichten, Daten-Lizenz-Regel, Disclaimer) · Phasen P0–P4 |
