# WH-004 — Journal-Visual- & Publikations-Architektur (Forschungstagebuch)

> **Status:** AKTIV (2026-11-28, WP-035) · Vorgeschichte: WH-002 (Publikations-Vision „Digitale Intuition"),
> WP-030 (Tagebuch + HF-Static-Space), WP-034 (Explorer v3, EX-1…6).
> **Scope:** Stabile Architektur für den Visual-Layer des Forschungstagebuchs (three.js) und die
> Publikations-Ziele (HF-Space + GitHub-Spiegel). Kein Edge-Claim, kein Signal-Bot (I-7, D-45a).

## 1. Zwei Publikationsziele, eine Quelle (D-J1)

| Ziel | Was | Richtung |
|---|---|---|
| **HF-Space `ogerl/tpf-forschungstagebuch`** (static, öffentlich) | gerendertes self-contained HTML (Build `build_journal_html.py`, Quelle-SHA im Header) | Upload je Kapitel-Append (Nutzer-Gate = Posten) |
| **GitHub-Spiegel `ogerly/tpf-forschungstagebuch`** (public) | Quelle (`forschungstagebuch.md`) + generiertes `index.html` + `build/` + `README.md` (prominenter HF-Verweis) + `LICENSE` CC BY 4.0 | Push je Kapitel-Append |

- **Quelle der Wahrheit = TPF-Root** (`site/forschungstagebuch.md`, AAMS-Record dahinter). Beide Ziele sind
  Artefakte; Sync immer Quelle → Build → beide. Beide verweisen kreuzweise (HF-Fußzeile ↔ GitHub-README).
- Der Spiegel ist **kein Agent-Workspace** (kein AAMS-Contract, kein `WORKING/`) — reines Publikations-Artefakt.
- Keine Secrets in Repo oder Space (D-6, Guard); Tokens nur in Root-`.env`.

## 2. Visual-Layer (three.js) — fünf Regeln (D-J2…D-J6)

- **D-J2 Belegt-Pflicht:** Jede Szene deklariert Datenquelle + SHA + I-7-Label. Keine Deko-Szenen. Der
  Szenen-Katalog lebt im WP (aktuell WP-035 §1.1: S1 Zustandsraum-Flug, S2 D-38-Markierungen, S3 Zigzag-Läufe,
  S4 v6-Konstellation) — neue Szenen werden registriert, bevor sie gebaut werden.
- **D-J3 Static + selbstgenügsam:** `sdk: static` bleibt; three.js **inline gebündelt** (kein CDN-Drift);
  alles läuft ohne Backend, lokal reproduzierbar über `build/`.
- **D-J4 Story-first:** Lesetext vollständig ohne JavaScript lesbar. Szenen = Kapitel-Anhänge mit
  „Was soll ich sehen?"-Text + Beleg-Zeile. Lazy-Init (IntersectionObserver), pausierbare Loops, mobil-tauglich.
- **D-J5 Ehrlichkeit:** OOS-Schonfenster 2025–26 bleibt sichtbares Loch; Shadow-live ist als „ab hier
  live/OOS" markiert; interaktive Ansichten machen keine Vorhersagen — sie zeigen belegte Vergangenheit +
  Shadow-Fortschreibung.
- **D-J6 Story vs. Tool:** Das Tagebuch **erzählt** (kleine, kuratierte Szenen); der **Explorer** (WH-002/
  WP-034, EX-1…6) **analysiert** (Lesart-Panel, Filter, volle Interaktion). EX-6 (Bot-Tagebuch-Viewer) wird
  aus denselben Datenquellen gespeist — kein Doppelbau, keine doppelte Wahrheit.

## 3. Social-Kanäle (D-J9)

Die Publikation hat drei Ziele (D-J1) und jetzt drei **Social-Kanäle**: **X** (≤ 280 Zeichen, knapp), **Telegram** (600–1.200 Zeichen, erzählend) und **LinkedIn** (1.000–1.600 Zeichen, Professional/Methodik). Regeln: Zahlen nur mit Quelle (D-J2) · **I-7-Disclaimer auf jedem Kanal** (kein Anlagerat, kein Signal, kein Gewinnversprechen) · **jeder Post = NUTZER-Gate** (Entwürfe durch den Agenten, Posten durch den Nutzer) · keine Kursprognosen, keine Signal-Sprache · Batches in `site/social/` · die Faszination liegt in der Methodik und der Ehrlichkeit (Zurückgezogenes-Liste), nicht in Hype.

## 4. Datenpflichten (unverändert bindend)

D-1 (kuratiert) · D-4 (kausal — Szenen zeigen nie Daten, die zur dargestellten Zeit unbekannt waren) ·
I-7 (Labor/Deskription, Disclaimer wandert mit) · D-45a (echter Test = E1–E4 2027) · Freeze-Zitate:
„trainiert auf Freeze v1.0, af72229d…" wherever m4-v1.0-Szenen entstehen.

## 5. Deploy-Klon-Konvention (D-J8, v1.2)

- `WORKING/TOOLS/hf/github_journal_repo/` = **Deploy-Klon** des öffentlichen GitHub-Repos
  `ogerly/tpf-forschungstagebuch` — eigenes `.git` = die Push-Mechanik, bewusst KEIN Teil der
  Monorepo-Historie (**`.gitignore`-Eintrag statt Gitlink**; Präzedenz: Trendkorridor-Klon wird als
  Dateien getrackt, der Spiegel ist aber abgeleitet + öffentlich — verlustfrei ignorierbar).
- **Monorepo-Wahrheit bleibt:** Quelle (`site/forschungstagebuch.md`) + Build (`build_journal_html.py`).
  Verlust des Klons = verlustfrei (`git clone` + Re-Build + Re-Push).
- Push-Flow: Quelle bearbeiten → Build → `index.html` + Quelle in den Klon kopieren → Commit + Push dort
  (Präzedenz `1188db1`); HF-Upload parallel über `upload_journal.py`.

## 6. Changelog

| Version | Datum | Änderung |
|---|---|---|
| v1.0 | 2026-11-28 | Erste Fassung: D-J1…D-J6 (Publikations-Ziele + three.js-Regeln), Szenen-Katalog → WP-035 §1.1 |
| v1.1 | 2026-11-28 | **D-J7 MEHRWERT-KRITERIUM (G5-Feedback WP-035, Nutzer: S1b-Glow = „Zuckerwatte, kein echter Mehrwert"):** Eine Szene bleibt nur im Journal, wenn sie Information trägt, die eine 2D-Darstellung nicht trägt — Ästhetik allein reicht nicht. **Visual-Layer PAUSIERT** (S1/S1b bleiben zweimodig live); Wiedereinstieg über WP-036 (PARK), Kandidaten: S4 (v6-Konstellation, erst nach Audit) und S5 (Kaskaden-Raum, wörtlich belegt) |
| v1.2 | 2026-11-28 | **D-J8 DEPLOY-KLON-KONVENTION (WP-037/038, Commit `8a95d21`):** der GitHub-Spiegel = Deploy-Klon mit eigenem `.git` (Push-Mechanik) → im Monorepo `.gitignore` statt Gitlink; Monorepo-Wahrheit = Quelle + Build; verlustfrei re-klonbar + Re-Build + Re-Push · Changelog-Überschrift repariert („| 4. Changelog" → §5) |
| v1.3 | 2026-11-29 | **D-J9 Social-Kanäle** (X · Telegram · LinkedIn — Format, Ton, Pflichten; NUTZER-Gate je Post; Batches in `site/social/`) · Erste Batch: v6-Ergebnis (WP-040) |
