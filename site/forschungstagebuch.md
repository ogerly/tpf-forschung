# 🔭 Das TPF-Forschungstagebuch

> **Ein Begleitbericht zu unserer Forschung** — locker erzählt, wissenschaftlich sauber.
> Alle Zahlen stammen unverfälscht aus unserem AAMS-Record (Langzeitgedächtnis, Diary, Whitepapers).
> Stand: **27. November 2026** · Seite generiert aus `site/forschungstagebuch.md`

## Das Ziel, das wir nie aus den Augen verlieren

Wir bauen ein Werkzeug, das den Zustand eines Marktes *liest* — durch die Linse von gleitenden
Durchschnitten, die wir als **Tiefpassfilter verschiedener Ordnung** verstehen — und dem Menschen
sagt: *„So sieht die Lage aus, hier sind die Wahrscheinlichkeiten, du entscheidest."*

- **Kein Signal-Bot.** Kein „kauf jetzt!". Sondern: Restweg und Restdauer bis zum nächsten
  Wendepunkt, als Verteilung — damit der Mensch seine eigene Risikodosis wählen kann.
- **Die drei Hausregeln** (wer sie bricht, wird öffentlich reuevoll zurückgezogen):
  1. **Keine Zukunft im Rücksack** — alles ist kausal; was das Modell bei *t* weiß, war bei *t* bekannt.
  2. **Nullen zählen doppelt** — ein ehrliches „da ist nichts" ist mehr wert als ein schönes „da ist was".
  3. **Out-of-Sample nur einmal** — die Zukunft ist ein Verbrauchsgut; danach: Live-Daten sammeln, warten.

---

## Kapitel 1 — Der Anfang: „gestrichelte Linien in die Zukunft" *(7.–8. November)*

Alles begann mit einer Bildidee: Ein Bitcoin-Chart, in dem jede Zeitebene ihre eigenen
Extrem-Punkte-Vektoren trägt — Grün von Tief zu Hoch, Rot von Hoch zu Tief — und der jeweils letzte
Vektor wird **gestrichelt in die Zukunft** verlängert. Wo sich die Strahlen kreuzen, spannen sich
„Zangen" um die Zukunft. Klingt poetsisch? War es auch. Aber es war *konstruiert*: echte
Binance-Daten, 13 Zeitebenen von 5 Minuten bis 120 Tagen, alles in einer einzigen HTML-Datei.

**Was dabei rauskam:** eine richtige App (v2), Default-Ansicht 30D, Korridore, Projektionsknoten,
Trichter. **Was wir nicht wussten:** dass wir damit gerade erst das Mikroskop gebaut hatten und
noch gar nicht wussten, *woauf* wir schauen sollten.

## Kapitel 2 — Das Swap-Labor lernt Demut *(9.–10. November)*

Parallel bauten wir einen Swap-Simulator (v5) mit einem Regelwerk aus zehn Regeln, die wir aus
einem Erklärvideo über Chart-Lage destilliert hatten — „Feder spannt", „Durchbruch", „Fächer".
Dann das große A/B: Regeln auf Zeitraum A fixieren, auf Zeitraum B gegeneben.

**Ergebnis:** Die simple Regel R0 („niemals mit Verlust verkaufen") hielt out-of-sample.
Die zehn eleganten MA-Regeln — **alle nicht**. Lift zu klein, n zu klein, teils falsches Vorzeichen.
> *Lektion 1: Eleganz ist keine Evidenz. Die Demut kam gratis dazu.*

## Kapitel 3 — Die Wende: MAs als Tiefpassfilter *(11. November)*

Der Blickwandel, der alles prägte: Ein gleitender Durchschnitt ist ein **Tiefpassfilter** —
er lässt nur das Langsame durch. Und ein Zustandsvektor aus Abständen, Verdichtung, Steigung und
Beschleunigung über neun Zeitebenen ist vielleicht *lesbar*. Wir nannten den Strang **TPF**
(„Tiefpassfilter verschiedener Ordnung"), froren die Ideen als Spezifikation (WH-001) und begannen
mit dem Handwerk: **M1** — Datenprüfung. Neun Zeitebenen, 2017 bis heute, 35 Datenlücken — jede
einzelne eine echte Binance-Marktunterbrechung, per API verifiziert. 100 % Cross-Check.

Dann **M2**: die Trainingsmatrix. **4.554.937 Zeilen × 388 Spalten, 7,07 GB** — der gesamte
Mehr-Zeitebenen-Zustand der BTC-Geschichte, kausal, ohne jeden Blick nach vorn.

## Kapitel 4 — Die ersten Nullen (und warum sie Gold sind) *(11.–12. November)*

Jetzt die große Neugier: Steckt ein Muster im Zustandsraum? Die Antworten kamen hart und ehrlich:

- **Kein Vorlauf:** Die 1m-Ebene *führt* die 15m-Ebene nicht (nach Autokorrelations-Kontrolle).
- **Keine Verdichtung vor Bewegung** — hinter den scheinbaren Signalen steckte Volatilitäts-Clustering.
- **Die „50/100-Nachzieh-Story"?** Nicht bestätigt (Mehrfachtest-Bonferroni: p = 0,040 > 0,0056).
- Ein externes Review (Claude) zerlegte unsere erste Labeling-Runde komplett — **zu Recht.**
  Die Kern-Einsicht: Die AUC > 0,5 misst sehr wahrscheinlich **Volatilität, nicht Richtung.**
> *Lektion 2: Eine sauber dokumentierte Null rettet dich später vor drei Fehlinvestitionen.*

## Kapitel 5 — Die Kaskade: ein schöner Traum trifft eine Null *(12.–14. November)*

Der Vorschlag: Muster „kippen" in den feinen Zeitebenen und pflanzen sich nach oben fort —
eine **Kaskade**. Wunderschön erklärt. Wir präregistrierten den ehrlichsten Test, den wir
hatten: die **mechanische Fortpflanzungs-Null** (Block-Bootstrap + GARCH-Pfade). Ergebnis:
Die reale Kaskade lag *in der Null-Bandbreite*. Die Struktur existierte — aber auch in
Zufallskursen. Zusätzlich entlarvte die Kontrolle unseren „Lift 61" als **Sperrzonen-Artefakt**:
Nach Korrektur: 1,02–1,09. Ouch. Und trotzdem: das Werkzeug (Dual-Null) war ab da unverzichtbar.

## Kapitel 6 — Der Mensch als Messgerät *(14.–16. November)*

Idee des Nutzers: Markiere Wendepunkte *von Hand* auf nacktem Kurs (ohne MAs) — als einmalige
Kalibrierung. Wir bauten das Werkzeug, der Nutzer markierte 32 Läufe auf zwei Zoomstufen.
Das Resultat überraschte alle: Die **menschliche Markierung lag in 10 von 10 Testzellen über
der Null** (Spitzenwert: 83 % Treffer vs. 18,7 % Zufall), Lift 11–14× auf 4h–12h.
Das Kalibrierte: **12h als Hauptskala** (mit Gate: mindestens 150 unabhängige Läufe —
gemessen: 207 ✓).
> *Lektion 3: Das menschliche Auge ist ein verdächtig gutes Messgerät — wenn man ihm den
> richtigen Versuchsaufbau gibt.*

## Kapitel 7 — DER DURCHBRUCH: Phase D *(17.–19. November)*

Die Lauf-Achse: *Gegeben der Zustand — wie weit (Restweg) und wie lange (Restdauer) bis zum
nächsten signifikanten Wendepunkt?* Als Verteilung, nicht als Punkt. Wir registrierten 30
Zähl-Zellen (3 Schwellen × 2 Ziele × 5 Quantile), Grundlinie = kausale M0-Lesart, Null = Dual
(Block + GARCH), bewertet mit Pinball-Loss.

**In-Sample: empirisches p = 0,000 in allen vier Null-Zielen.** Die Primärzelle (k3 × p50):
Restweg +0,0265, Restdauer +2928 Minuten besser als die Grundlinie.
Und dann der harte Teil: **Out-of-Sample, genau ein Pass** — vorzeichenstabil, aber gedämpft
(Restweg +30,4 % des In-Sample-Werts, Restdauer +38,2 %).
> *Lektion 4: Der Durchbruch war real — aber In-Sample überschätzt ~2,5–3×. Wir haben es
> so dokumentiert, weil es so ist.*

## Kapitel 8 — Der Stresstest: ETH *(19.–22. November)*

Transfer auf ein zweites Asset (Nutzer-Entscheidung: ETHUSDT, volle Pipeline). Ergebnis in
Kürze: In-Sample transferierte das Muster (6/6 Zellen), aber out-of-sample **überlebte die
Restweg-Vorhersage nicht** (alle k negativ) — nur Restdauer kam schwach durch (~6,7 % des
In-Sample-Werts). Der amp-Gain auf ETH: primär ein In-Sample-Artefakt der Volatilitätsdynamik.

In denselben Tagen: **drei externe Reviews** eingearbeitet (D-41…D-49: kapazitätsgleiche
Grundlinien, Purged-CV, TOST-Äquivalenz, Shadow-2027-Plan) und dann das Handwerkshighlight —
**FREEZE v1.0**: 70 Artefakte signiert (`af72229d…`), 9,7 Millionen Kerzen zweifach gecrosscheckt
(0 Fehler), Requirements eingefroren. Ab jetzt zitiert jedes Modell: *„trainiert auf Freeze v1.0."*

## Kapitel 9 — Das erste Modell *(23. November)*

Vorher noch Reparatur: Ein Audit fand, dass unsere Grundlinie **leaky** war (sie las die
Endzeit der Pivots, ohne Bestätigungslogik). Wir bauten das **kausale M0** (Richtung erst ab
Bestätigungszeit) — und der Kontrast **hielt**: 30/30 Zellen, p = 0,000 ×4. (Nebenbei ein
kleiner Thriller: Ein Selbsttest-Modus hatte den kanonischen Report überschrieben — der
**Freeze-Wächter** schlug sofort an. Helden des Alltags.) Das Lehrstück wurde umgeschrieben:
Der Modell-Vorteil war vorher *unterschätzt* worden.

Dann: **m4-v1.0**, das erste eingefrorene Modell des Projekts — HGBR-Quantile für Restweg und
Restdauer (k3 × p50 × 12h), trainiert auf Freeze v1.0, portabel als ONNX. Und die erste
öffentliche Präsenz: **Hugging Face** — Zustands-Explorer (Space), Trainingsdaten-Slice (Dataset),
Modell-Repo.

## Kapitel 10 — Der Robo-Trader-Wettbewerb *(23.–25. November)*

Die Frage des Nutzers: *Was wäre gewesen, wenn 1.000 $ — verteilt auf Maschinen mit unserem
Modell — bis heute gehandelt hätten?* Also: ein Labor auf der BTC-Historie, Gebühren 0,4 %,
Verlust-Verbot, Wiedereinstiegs-Deckel. Erstlauf v1: **kein aktiver Roboter schlug DCA oder
Buy&Hold** (Zufall starb an den Gebühren, −57 %). v3 („nur Modell"): alle neun Modell-Bots
1,2×–1,67× — solide, aber eben nicht über Buy&Hold (8,4×) und DCA (39,3×).
v4 brachte den Befund **D-1: der Deckel-Totblock** — zu viele Regeln erdrückten die Bots
(1 Trade, dann 7 Jahre Parken). Der Nutzer widerrief zwei Regel-Ideen mit einem starken Satz:
*„Das ist eine Regel."* Damit war die Richtung klar: weniger Mechanik, mehr Verstehen.

## Kapitel 11 — Der Austausch: v5a/v5b *(25.–26. November)*

*„Im Grunde müssen die Roboter sich austauschen können."* Also: ein sequenzielles Forum mit
113 Entscheidungs-Momenten × 9 Bots = **1.017 echte LLM-Calls** (lokal, LM Studio, qwen3.8-27b).
Nach Fehlversuchen (Reasoning-Tokens fraßen das Antwort-Budget; 30 % der Calls fielen auf den
Boden) kam die Reparatur: max_tokens 16.384, bis zu 4 Retries, jedes Call auditiert.

Das Ergebnis (v5b-FINAL) hatte es in sich: Der scheinbare Sieger war ein **Artefakt**
(fehlgeschlagene Calls = stille HOLDs = versehentliches Buy&Hold) — nach Reparatur
**Rollentausch**, fünf von neun Bots **bit-identisch** (Herde!), Gewinner nicht robust.
Drei Sessions brachen am Context-Limit — jedes Mal *nur* die Enddokumentation, nie Daten.
(Unser Langzeitgedächtnis überlebte jede Session. Das ist übrigens genau sein Job.)

## Kapitel 12 — v5c: der saubere Test *(26.–27. November)*

Präregistriert und gezählt: **OPEN** (mit Forum) vs. **BLIND** (ohne), neuer Score
(S1 = realisierter Netto-Gewinn primär, S2 = Finalposition nur als Tie-Breaker, S3 = Endwert
nur Referenz), **kein stiller Fallback** (gescheiterter Call = INVALID, geloggt, nie HOLD).

**Das Fazit in zwei Sätzen:**
1. **Das LLM entscheidet besser als Schwellen-Regeln: 9 von 9** — jeder BLIND-Bot schlug
   seinen mechanischen Zwilling (+19 % bis +68 %).
2. **Aber der Austausch macht die Bots nicht klüger — er macht sie gleich.** Mit Forum:
   3 Ergebnis-Pfade. Ohne: 6. Der beste BLIND-Bot verlor im Forum seinen Vorsprung
   (−570 $ realisiert). Herden-Verhalten ist ab jetzt ein **gemessener Effekt**, kein Verdacht.

Damit ist die Kernfrage des Wettbewerbs (P-3: *„Schlägt der Austausch die Mechanik?"*)
sauber beantwortet: **als Trainings-Zieltafel taugt der Gewinner-Wettbewerb nicht — kein
stabiler Gewinner.** Als *Instrumenten*-Befund ist er Gold wert.

## Kapitel 13 — Live: das Modell wird täglich gefragt *(27. November)*

Der Shadow-Run (seit 22.11. sammeln wir täglich BTC/ETH/XRP-Kerzen für das OOS 2027)
bekam seinen zweiten Stock: **Shadow-Predictions**. Das gefrorene m4-v1.0 wird jetzt **täglich
befragt** — Restweg, Restdauer, Bein — auf wachsenden Daten, mit einem Paritäts-Selbsttest, der
jeden Lauf gegen die kanonischen Matrizen rechnet (**bit-exakt**). Registrierte Auswertungstermine:
**31.3.2027 · 30.6.2027 · 30.9.2027 · 31.12.2027** — kein Retraining davor. Die Zukunft wird
nicht angeguckt, sie wird *getimet*.

## Kapitel 14 — Die Herde fragt die Pioniere *(27. November)*

Der Nutzer drehte den Spiegel: Er formulierte einen Brief an **fünf Frontier-Modelle** (Claude,
Gemini, ChatGPT, Grok, Mistral) — komplette Faktenlage, keine Schönfärberei, und seine Philosophie:
*„Die Gleichheit ist für mich das selbe wie mit den Durchschnitten"* — das Forum als zehnter MA,
ein Tiefpass über Meinungen. Pioniere als herde-zuwideres Grenztesten; die Herde beobachtet sie,
übernimmt Erfolge und bleibt bei Misserfolg einig.

Fünf Antworten kamen zurück, plus eine Meta-Synthese (Claude über alle fünf). Was dann geschah,
war die beste Demut-Übung seit Kapitel 2: **Wir prüften jede Antwort Punkt für Punkt — und die
Meta ebenfalls.** Vier Stellen der Meta hielten der Prüfung nicht stand (eine „Schätzung", die aus
den publizierten Zahlen nicht ableitbar war; zwei Design-Kritiken mit schiefem Grund; eine
überzeichnete Konsens-Zeile). Die Konsens-Liste selbst hielt — und die war härter als alles,
was wir über uns geschrieben hatten:

- **Der härteste Einwand steht in allen fünf Antworten:** Wir haben vermutlich den **Modus eines
  einzigen 27B-Modells** gemessen — auf vorverdichtetem Input (nur die 12h-Lesart), ohne
  Erfolgs-Rückmeldung. Keine Markt-Herde. C-2 bleibt ein gemessener Effekt, aber jetzt gescopet.
- **Pionier-Score nur aus BLIND-Läufen** (5/5) · **P-3 ist tot** (5/5) · **D-38 replizieren** (4/5).
- Und die schönste Verschärfung unserer eigenen These: **Das Forum erzeugt einen Modus, keinen
  Mittelwert.** Ein Mittelwert verwässert Minderheiten-Wissen — ein Modus löscht es. Die
  MA-Analogie des Nutzers überlebt präzisiert: *Austausch verwandelt eine Verteilung in einen Punkt.*

Die Ironie nicht unerwähnt: Wir fragten andere Modelle nach unserer Herde — und die Antworten
bildeten selbst eine Herde. Aber fünf unabhängig trainierte Modelle, die konvergieren, sind etwas
anderes als neun Bots mit denselben Gewichten. Diese Konvergenz zählt als Evidenz.

## Kapitel 15 — „Es ist noch kein Boden" *(27. November)*

Dann drehte der Nutzer das Teleskop vom Agent-Layer zurück aufs Ziel. Sein Einwand: Das menschliche
Auge sieht den **ganzen Chart** — die alten Spitzen, die Tiefe gegenüber der Geschichte (*„60k ist
immer noch mächtig, aber es war doppelt so hoch"*). Genau das können unsere 391 Features nicht:
die SMA200 auf 1d reicht 200 Tage zurück, nicht zwei Jahre. **Eine echte Feature-Lücke** — die
Allzeithoch-Distanz wanderte auf die Kandidatenliste (Zyklus-Position als kausales Merkmal).

Dazu die Zwei-Spiele-Unterscheidung, die jetzt unser Kompass ist: Das **Geduldsspiel** (investieren,
„erst wieder ansehen wenn 100k") gewannen in unseren eigenen Daten immer die Baselines — kein
Robotter kam darüber. Das **Schwankungsspiel** (Zwischenschwankungen mitnehmen) ist das eigentliche
Feld des Modells: *„Es ist noch kein Boden"* — die Lesart, wie weit und wie lange es bis zur
echten Wende noch ist. **Der exakte Boden ist nicht das Ziel** — die richtigen Stellen: kurz davor,
an der Spitze, kurz danach.

Und dann der PIVOT. Aus der Antwortrunde war ein Regel-Audit geworden (27 Regeln, jede einzeln
diskutiert) — und der Nutzer zog durch:

*„Die Maschine entscheidet. Die Persönlichkeit macht sich dadurch bemerkbar. Der Mensch prüft nur
die Ergebnisse und wird erkennen, wenn der Richtige den besten Weg hat. Keine Regeln mehr."*

Gestrichen: die verordneten Persönlichkeiten (Schwellen), das vorgeschriebene Antwortformat, die
Rollen, die Treffer-Fenster. Behalten — per Nutzer-Override: das **Verlust-Verbot als oberste
Regel** (*„nie bei Verlust verkaufen / parken. Ein deutlicher Gewinn muss vorhanden sein"* — kein
Hebel, kein Hochrisiko). Kein Turnier mehr: *„Wir schauen, wer am Ende einfach das meiste Kapital
hat — wo die Gains und Margen am besten sind."* Damit ist **P-3 endgültig beendet** — kein
Gewinner-Trainings-Target, nie wieder.

Was bleibt, ist **v6-FREI**: neun freie Bots mit einem **persönlichen Tagebuch** — jede eigene
Entscheidung, jeder eigene Ausgang wird gespeichert. Persönlichkeit emergiert aus der eigenen
Historie statt verordnet zu werden; und zum ersten Mal lernen die Bots aus ihrem eigenen Erfolg
und Misserfolg — genau die Lücke, die die Antwortrunde in unserem v5c-Design nachgewiesen hatte.
Dazu eine Langfrist-Sicht (Allzeithoch-Distanz, Drawdown, Monatsblick) und eine maskierte
Kontroll-Bedingung — denn qwen kennt die BTC-Geschichte aus seinem Training. Der Orchestrator
läuft (neue Session, hintergrund); die freien Bots starten, sobald die vier letzten Design-Entscheidungen
gefallen sind.

## Kapitel 16 — Der Explorer zeigt jetzt die Lesart *(27. November — kurz notiert; groß kommt später)*

Der Zustands-Explorer (unser einziges Nutzer-Gesicht) bekam sein Kernstück: ein **Lesart-Panel** —
Restweg/Restdauer (k3×p50, m4-v1.0) an **4.974 historischen Stellen** (in-sample, gelabelt als
Kalibrierung) plus die wachsenden **Shadow-Predictions** (live). Und mittendrin ein absichtliches
Loch: das **OOS-Schonfenster 2025–2026** — hier fragen wir nicht (D-21). Sichtbar ist das Loch,
nicht versteckt.

Dazu: der **Langfrist-Blick** (ganze Geschichte im Log-Maßstab, Allzeithoch-Distanz, Drawdown —
die „erster Blick"-Sicht des Nutzers: *„60k ist mächtig, aber es war doppelt so hoch"*) und der
Ehrlichkeits-Layer (Zwei-Spiele, D-38-Scoping, I-7). Die Lesart lautet ab jetzt lesbar:
*„Im Zustand bei t erwartet das Modell x % weiteren Weg und y Restdauer — die Grenze der Ehrlichkeit
steht daneben."* Das Bot-Tagebuch (v6-FREI) folgt, wenn die freien Bots gelaufen sind.

---

## Kapitel 17 — v6-FREI: Die Maschinen entscheiden *(27.–28. November)*

Nach v5c war klar: **Foren homogenisieren.** Also haben wir für die nächste Runde das Gegenteil gebaut —
das Tagebuch versprach es schon: **v6-FREI.** Neun Bots (F1–F9), **identisches Setup** — keine verordneten
Persönlichkeiten, keine Schwellen, keine Rollen, **kein Forum**. Jeder Bot ist isoliert. Was ihn unterscheiden
soll, entsteht nur aus zwei Dingen: seinem **Tagebuch** (eigene Entscheidungen + von der Engine kausal
ergänzte Ausgänge + eine kurze Selbstreflexion, die er je Entscheidung selbst schreibt) und seinem **Seed**.
Die Nutzervorgabe bleibt die oberste Regel: **Nie mit Verlust verkaufen.** Alles andere darf der Bot selbst
entscheiden — auch *wann er wieder hinsieht* (kein fester Takt mehr; er nennt je Antwort sein
`next_check_hours`, die Engine klemmt das auf 1–720 Stunden). Call-Budget: **170 Blicke** je Instanz
(1,5 × die 113 v5c-Momente) — ist es leer, wird der Bot eingefroren, mit Position zum Stichtag bewertet.

Neu ist auch der Input: neben der gewohnten 12h-Lesart (Restweg/Restdauer) bekommt jeder Bot die
**Langfrist-Sicht** — Allzeithoch-Distanz, 365-Tage-Drawdown, 30-/7-Tage-Änderung, Lage im 30-Tage-Feld.
Das ist die Zahl zur Nutzer-Einsicht *„60k ist mächtig, aber es war doppelt so hoch."* Und weil qwen die
BTC-Historie aus dem Training kennt, laufen zwei Arme parallel: **natural** (Datum + absolute Preise) und
**masked** (ohne Datum, ohne Preis-Achse — nur relative Werte; ein Selbsttest erzwingt das). Differiert das
Verhalten zwischen den Armen, wissen wir, wie viel „Wissen" nur Trainings-Erinnerung ist.

**Was bei v5 rauskam — die Bilanz, die v6 nötig machte:** v5b lieferte den verrückten Befund (fünf von neun
Bots bit-identisch, der „Sieger" ein Repair-Artefakt), v5c den sauberen: **Das LLM schlägt Mechanik 9/9**
(+19 bis +68 % gegenüber den Regel-Zwillingen), **aber der Austausch macht die Bots nicht klüger — er macht
sie gleich** (3 Ergebnis-Pfade mit Forum vs. 6 ohne; der beste BLIND-Bot verlor im Forum −570 $). Damit war
P-3 („der Gewinner definiert das Trainings-Ziel") endgültig beendet — kein Turnier mehr, nur noch ein Audit:
*„Wir schauen, wer am Ende einfach das meiste Kapital hat."*

**Das Tagebuch wirkt:** Leser **Lars Corsmeyer** ([seine Konversation](https://www.skool.com/ki-champions/wie-lesbar-ist-der-zustand-eines-marktes-ein-offenes-experiment-mit-gleitenden-durchschnitten-als-tiefpassfiltern?p=2202bc0a)) stellte die erste externe Rückfrage (*„Liefen die fünf
bit-identischen Bots mit oder ohne Forum?"* — Antwort: mit, v5b/v5c-OPEN; die forum-freie Kontrolle war
BLIND mit 6 Pfaden) und schlug drei Interventions-Arme vor — falschen Konsens einspielen, Sprecher-Reihenfolge
permutieren (unsere Reihenfolge war fixiert — berechtigter Einwand!), ein Modell aus einer anderen Familie
ins Forum setzen. Genau die Kausal-Tests, die uns noch fehlen. Registriert, warten auf GO.

**Das Tagebuch wirkt (2):** Das Posting läuft inzwischen in ~15 Skool-Foren — zwei Antworten sind es bisher,
und beide haben das Projekt weitergebracht. **Rolf Hafner** ([seine Konversation](https://www.skool.com/ki-vordenker-unternehmer/wie-lesbar-ist-der-zustand-eines-marktes-ein-offenes-experiment-mit-gleitenden-durchschnitten-als-tiefpassfiltern?p=8806726b))
hat im Kleinen repliziert — öffentliche 1h-Daten, 4 statt 9 Zeitebenen — und kommt auf genau unsere
208 Wendepunkte (der registrierte D-38-Anker, 12h k3) und nah an unsere Fehlerwerte. Dann korrigierte er
uns: Seine −10/−1-%-Werte sind Kreuzvalidierung (innerhalb 2018–2024), kein Out-of-Sample — unsere erste
Antwort hatte daraus mehr abgeleitet, als sie hergeben. Wir haben die Unterlagen korrigiert (Record,
nicht schönreden) und gleich das schmerzhafte Eingeständnis dazugelegt: Drei der registrierten Prüfungen —
Purged-CV mit Embargo (D-43), Lernkurve (D-41a), TOST-Äquivalenz (D-44a) — waren bis dahin **nicht gelaufen**.
Sie laufen jetzt. Und die Nachhol-Prüfung ist durch (29.11.): **Er hatte recht.** Unter der registrierten
Purged-CV (K = 5 zeitliche Folds, Bein-Purge, 15-Tage-Embargo, volle Selektionsmatrix) **dreht der Kontrast** —
Restweg −11,0 % / Restdauer −32,0 % gegen die 4-Größen-Grundlinie (nur der jüngste Fold schwach positiv),
gegenüber +67/+62 % In-Sample. Der Shift-Test legt den Mechanismus frei: Auch zeitlich VERSCHOBENE Features
schlagen die Grundlinie noch um +9 % (Median) — der 391-Feature-Rumpf gewinnt allein durch Kapazität; der
echte Alignment-Gewinn liegt darüber nur bei der Restdauer (p_emp 0,25 bei 20 Ziehungen — *eine Spur, kein
Beleg*: Rolfs eigene Sprache). Der 30/30-In-Sample-Befund war damit ein In-Sample-Phänomen. Der ehrliche
Richter bleibt der Shadow-Run bis Ende 2027. Und seine Macht-Frage — was kann der Shadow-Run bis März 2027
überhaupt entscheiden, bei nur ~7 neuen Beinen bis dahin? — ist als vorab registrierter Test (T-Ext-R2)
angenommen: Er arbeitet sie aus, ohne unsere Shadow-Daten anzufassen.

**Erster Blick in den laufenden Versuch** *(Stand 28.11., 19/54 Instanzen, 0 INVALID — Zwischenstand, keine
Auswertung)*: alle fertigen Bots nutzen ihr Budget bis zum letzten Call (ø Wiedersehen alle 87–154 Stunden —
170 Blicke decken nur ~3 Jahre des 8,6-Jahres-Fensters ab, dann frieren sie ein). Endkapital-Spanne bisher
1.731–11.338 $ (Ø 6.194 $; B&H: 8.417 $), 16/19 mit gebundenem Kapital am Stichtag, 3/19 vollständig in Cash.
Und die Seed-Streuung innerhalb eines einzelnen Bots ist groß (F4: 8.347 $ vs. 1.743 $). Genau das ist die
Frage F1: **Entsteht ohne verordnete Persönlichkeit überhaupt unterscheidbare, stabile Handschrift — oder nur
Seed-Rauschen?** Die Vollmatrix (54 Instanzen: 9 Bots × 3 Seeds × 2 Arme) läuft; danach erst das Audit.

---

## Visual-Anhang A — Der Flug durch den Zustandsraum *(28. November)*

Was soll ich sehen? **Jeder Punkt ist ein 12h-Zustand von BTC seit August 2017** — und nicht nur Preis
gegen Zeit: Die vertikale Achse ist der Kurs (log-Skala), die Tiefe ist der **Abstand zur MA200** — kausal,
jeder Punkt kennt nur den SMA200-Stand, der zu diesem Zeitpunkt tatsächlich bekannt war. Die Farbe ist die
bestätigte Bein-Richtung (D-53): grün = aufwärts, rot = abwärts; die goldenen Knoten sind die bestätigten
Pivots — genau die Hochs und Tiefs, die unsere Labels tragen. Was man sofort sieht: die großen
Abwärts-Beine (2018, 2022) sind genau die Phasen, in denen der Kurs TIEF unter der MA200 fliegt —
*„es war schon doppelt so hoch"* ist hier eine Achse, keine Erinnerung. Ziehen zum Drehen, Scrollen zum
Zoomen — alles läuft lokal, es werden keine Daten gesendet.

*Beleg: `data/BTCUSDT_12h.npy` + `data/BTCUSDT_1d.npy` (M1-Quellen) → SMA200 + `zigzag_confirm`
k3×σ_sel = 0,071839 (D-53) · 1.587 Zustände (hart gesampelt aus 6.744 12h-Bars) · 282 bestätigte Pivots ·
Selbsttests 7/7 inkl. Kausalitäts-Stichprobe · I-7: deskriptiv, kein Claim.*

**Zwischenstand (28.11., natural-Arm komplett):** Alle 27 natural-Instanzen gelaufen — **0 INVALID** in
4.590 Calls, jede exakt am Budget (170 Blicke). Erster Blick, keine Auswertung: Ø Endkapital ~6.300 $,
Spanne **1.731–11.338 $** (B&H: 8.432 $ · Zufalls-Band 234–5.454 $). Einige Bots liegen dauerhaft über B&H
(F6, F7, F1, F2), andere darunter — und die **Seed-Streuung innerhalb eines einzelnen Bots ist groß**
(F2: 9.525/7.914/3.934 · F4: 8.347/1.743/9.352). Zwei Verhaltenstypen zeichnen sich ab: **dauerhaft
gebunden** (99–100 % Zeit im Markt, Kapital am Stichtag gebunden) vs. **„aus und durch"** (~30 % Zeit im
Markt, komplett in Cash). Ø Zyklus-Gewinn je Bot: 7,6–28,4 % — deutlich über dem Gebühren-Boden. Der
**masked-Arm** läuft; wenn der durch ist, kommt der Kreuzvergleich (Trainings-Vorwissen-Kontrolle) und
dann das Audit. Zahlen bleiben Zahlen — Interpretation erst mit allen 54.

## Kapitel 18 — Das Ergebnis: v6-FREI *(29. November)*

Die 54 Läufe sind durch: 9 freie Bots × 3 Seeds × 2 Arme, **9.180 Calls, 3 INVALID (0,03 %)** — die
sauberste Messung der ganzen Robo-Reihe (128.781 s Rechenzeit, jede Antwort auditiert).

**Was die Messung sagt (F1–F5, deskriptiv):**

- **Baselines (F5):** Kein Bot-Ø schlägt DCA (13.166 $, mit Zufuhr) oder B&H (8.432 $) — 5/27 natural und
  6/27 masked liegen über B&H. **Aber:** alle 54 über dem Zufalls-Minimum, 43/54 über dem Zufalls-Maximum
  (234–5.454 $). Die LLM-Lesart ist kein Rauschen — sie schlägt Zufall klar, nur nicht Buy-and-Hold.
- **Das Budget ist die dominante Achse:** alle 54 frieren nach 170 Blicken ein (ø Wiedersehen alle 122 h) —
  sie decken nur **1,5–3,0 Jahre** des 8,6-Jahres-Fensters ab. Der Stichtags-Vergleich misst also
  Freeze-Positionen × Fensterende-Kurs; jeder B&H-Vergleich ist so zu lesen.
- **Die Maskierungs-Kontrolle greift:** **8 von 9 Bots sind besser im masked-Arm** — ohne Datum und ohne
  Kurs-Niveau (explorativer Vorzeichen-Test p ≈ 0,04; Ø +1.324 $; nur F7 dreht negativ). Das Trainings-
  Vorwissen über die BTC-Historie bremst eher, als dass es hilft. Die Lesart allein trägt.
- **F1 negativ, ehrlich:** die Seed-Streuung frisst die Bot-Unterschiede (Within-CV 0,33/0,16 > Between-CV
  0,23/0,07). Ohne verordnete Persönlichkeiten entstehen **keine seed-stabilen Handschriften** — und der
  Bot-Rang kippt zwischen den Armen (F7 1.→9., F5 7.→1., F3 8.→3.). Der masked-Arm halbiert die Streue.
- **F2 gemischt:** 38/54 Instanzen verbessern sich über die Lernkurve (erster vs. letzter Drittel ihrer
  Zyklen), 9 verschlechtern sich — Hinweise auf Gedächtnis-Nutzung, keine Eindeutigkeit bei kleinen n.
- **F3/F4:** Einstiege Median 4 in 8,6 Jahren (sehr wählerisch), Geduld-Anteil 96 % aller Entscheidungen,
  deklarierte Gewinnschwellen Median 5 % — realisiert wird im Durchschnitt deutlich darüber (Ø Zyklen
  7,6–28,4 %). Die Bots halten ihre eigene Linie freiwillig ein.

**Was das für die Geschichte heißt:** Die Maschinen entscheiden lassen war das Experiment — und die
Maschinen haben uns zweimal korrigiert: (1) ohne den Datum-Anker handeln sie besser — Trainings-Vorwissen
ist kein Freund; (2) freie Persönlichkeiten emergieren nicht stabil — die „Persönlichkeit" der v5c-Runden
war verordnet, in v6 ist sie Seed-Rauschen. Genau so war das Experiment gebaut: falsifizierbar, und es hat
geliefert. Der Visual-Anhang A oben zeigt denselben Datensatz, aus dem diese Zahlen kommen.

*I-7: Labor-/Deskriptions-Ebene. Kein OOS-Claim, kein Handelssignal. Der echte Test läuft 2027 (E1–E4).*
*Voll-Audit: `out/robo/v6_frei/audit_g4.{json,md}` · 54 Bot-Tagebücher in den `run.json`.*

---

## Was wir bis hier gelernt haben

1. **Der MA-Zustand allein ist kein Handels-Edge** — drei unabhängige Messungen, ein Urteil.
2. **Aber die Lauf-Achse trägt (mit Vorbehalt):** Restweg/Restdauer sind in-sample stark vorhersagbar,
   out-of-sample gedämpft (2,5–3× Überschätzung) — und unter Purged-CV **dreht der Kontrast zur
   4-Größen-Grundlinie sogar ins Negative** (D-43, 29.11.): die In-Sample-Stärke war großteils Struktur.
3. **Volatilität ≠ Richtung** — die meisten „Signale" waren Volatilitäts-Signaturen.
4. **Der Mensch kalibriert hervorragend** (83 % vs. 19 %) — wenn der Versuchsaufbau stimmt.
5. **Foren homogenisieren** — Austausch ohne Blinding erzeugt Einheit, nicht Klugheit. Und der
   Modus ist strenger als der Mittelwert: er löscht Minderheiten-Wissen.
6. **Freeze + Wächter + Audit > Vertrauen in gutes Wollen.**
7. **Wir suchten die Herde und fanden uns selbst** — sechs Frontier-Stimmen einig: gemessen wurde
   der Modus unseres eigenen Modells. Und: Bots ohne Gedächtnis haben keine Persönlichkeit,
   nur Sampling-Rauschen.
8. **Kapazität ist nicht Information** — 391 Features schlagen die 4-Größen-Grundlinie auch, wenn man
   die Features zeitlich VERSCHIEBT (+9 %); zieht man das Alignment heraus, bleibt eine Spur bei der
   Restdauer (p_emp 0,25), kein Beleg. (Rolf Hafner hat auf diesem Punkt recht behalten — externe
   Replikation ist das beste Werkzeug gegen die eigene Selbstüberschätzung.)

## Wo wir stehen — und wie es weitergeht

**Jetzt:** Shadow-Kette läuft täglich (02:10 Uhr, Kette: sammeln → vorhersagen), der Bestand wächst:
Trainingsdaten für 2027. Das Modell m4-v1.0 liegt bereit (Repo auf Hugging Face — privat, Public-Gate
offen). **v6-FREI ist durch** (Kapitel 18): 54/54 Läufe + Audit. Und der Purged-CV-Nachtrag (D-43) hat
den In-Sample-Kontrast unter dem Richtstuhl der Ehrlichkeit gedreht (siehe „Das Tagebuch wirkt (2)").

**Demnächst (registriert, Register WP-038):** Forum-Interventions-Arme (WP-041: falscher Konsens einspielen ·
Sprecher-Reihenfolge permutieren · zweite Modellfamilie — Runner gebaut, Selbsttests 5/5, Smoke-Freigabe
offen, Injektions-Quarantäne als feste Regel) · **T-Ext-R2: die Power-Analyse für die Shadow-Evals** — nur
~7 neue Beine bis E1 (31.03.2027), also wird vorher vorab registriert, was dort überhaupt entschieden werden
kann (Rolf Hafner arbeitet sie ohne unsere Shadow-Daten aus) · PBO/Deflated-Sharpe in die Audit-Werkstatt ·
Bot-Traces als öffentliches HF-Agent-Traces-Dataset (nach Audit + Redaction) · Volumen-Features (O3),
Makro-Block (D-48/49), LightGBM nur kapazitäts-bereinigt, Lehrschicht L-8 (aus den Call-Audits), v1.1-Freeze,
XRP-Klines-Backfill · Social-Media-Batch 1 (X/Telegram/LinkedIn) wartet auf Freigabe. Ein Landschafts-Scan
(WP-039) hält fest: Die freie Szene liest Text oder Signale — Filter-Zustands-Lesung mit
Vorregistrierungskultur ist öffentlich nicht belegt; Bestätigungen kommen von FinRL-X (Deployment-Gaps),
FreqAI (Walk-Forward) und der AFML-Methodik.

**Der Ehrlichkeits-Fußabdruck** (was wir zurückgezogen haben): „1m führt 15m", „Verdichtung vor
Bewegung", „50/100 bestätigt", U-3-Bruchrate, Kaskaden-Sichtbarkeit, D-38-„Kalibrierung hält"
(→ *konsistent*), der v5b-Erstsieger, **die „Pionier"-Lesart von D-38** (die 83 % waren
Rückwärts-Kalibrierung auf sichtbarem Chart — ein echtes, aber zurückwärtsgewandtes Messergebnis).
Jede einzelne war richtig wichtig.

> **I-7 / Disclaimer:** Alles hier ist deskriptive Forschung an einer Stichprobe (BTC-Historie).
> Kein Anlagerat, kein Handelssignal, keine Gewinnversprechen. Der echte Test läuft —
> getimed, nicht geguckt — im Live-Shadow-2027.

*Quellen: AAMS-Record (LTM #1–116, Diary, WH-001 v1.21, WH-003, WH-004 v1.3, WP-INDEX + Register WP-038;
Agent-Brief: WP-031/032 · Explorer v3: WP-034 · v6-FREI + G4-Audit: WP-033 · Korrespondenz & D-43-Nachtrag:
WP-037 · Landschafts-Scan: WP-039 · Social-Media-Kanäle: WP-040 · Forum-Arme: WP-041) ·
Freeze v1.0 `af72229d…` ·
Modell m4-v1.0 (Repo privat, Public-Gate offen) · Purged-CV-Nachtrag `out/m4_cv/` ·
Letzter Eintrag: 2026-11-29.*
