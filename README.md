# project-kropf-2027

Prognose von Stromverbrauch, Wasserbedarf und PV-Erzeugung für eine
Metallverarbeitungslinie im 15-Minuten-Raster, bis Ende Juli 2027.
Verwendet werden die NeuralForecast-Modelle NBEATS, NBEATSx und NHITS.

> **Hinweis:** Der Datensatz ist **synthetisch** und wird von `create_synthetical.py`
> erzeugt. Die Betriebswerte sind simuliert, das Wetter ist ein einfaches Klimamodell für
> Ingolstadt. Es gibt einen Wert je Viertelstunde. Messwerte reichen bis zum Stichtag beim
> Erzeugen (aktuell 14.12.2026, 09:00 Uhr Ortszeit). Danach sind nur Spalten gefüllt, die
> man vorab kennt (Kalender, Schichten, Urlaub).

## Projektstruktur

```
project_kropf_2027/
├── pyproject.toml             Projekt und Abhängigkeiten (für uv sync)
├── uv.lock                    Exakte Paketversionen
├── requirements.txt           Dieselben Pakete für uv pip install / pip
├── README.md
├── src/
│   └── project_kropf_2027/
│       ├── __init__.py
│       ├── ai.ipynb                       Explorative Analyse der Historie
│       ├── create_synthetical.py          Erzeugt den synthetischen Datensatz
│       ├── data_pipeline.py               Laden, Prüfen, Features, Long-Format
│       ├── db.py                          Verbindung zu SQL Server (zenon-Archivdaten)
│       ├── main.py                        Backtesting, Training, Prognose, Plots
│       ├── shelly_bridge.py               Shelly-Messwerte (MQTT) als OPC-UA-Server für zenon
│       ├── sql_import.py                  Messwerte aus SQL Server als Rohdaten-CSV
│       └── validate.py                    Datensatz prüfen, Prognose mit Vorjahr vergleichen
├── config/
│   ├── bridge.example.toml    Vorlage für die Shelly-Brücke
│   └── datenbank.example.toml Vorlage für die Datenbankverbindung
├── sql/                       SQL-Skripte: Datenbank, View, Rechte, Abfrage
├── data/
│   ├── raw/                   Rohdaten-CSV (nicht in Git)
│   └── processed/             Parquet-Cache aus der Pipeline (nicht in Git)
├── outputs/                   CV-Metriken, Prognosen (CSV/Parquet), Plots
└── lightning_logs/            Trainingslogs von PyTorch Lightning (nicht in Git)
```

## Installation

Benötigt Python 3.14 und [uv](https://docs.astral.sh/uv/). Es gibt zwei Wege, beide
installieren dieselben Pakete.

**Mit `pyproject.toml` und `uv.lock` (empfohlen):**

```bash
uv sync
```

**Mit `requirements.txt`:**

```bash
uv venv --python 3.14
uv pip install -r requirements.txt
```

`requirements.txt` installiert auch das Projekt selbst (`-e .`), damit
`python -m project_kropf_2027.main` ohne weitere Pfadangaben läuft. Wer eine Abhängigkeit
in `pyproject.toml` ändert, passt `requirements.txt` bitte mit an.

## Daten erzeugen

Das Skript schreibt `data/raw/synthetical_metallverarbeitung_15min_2024_2027.csv`.
Ohne Angabe reichen die Messwerte bis zur letzten abgeschlossenen Viertelstunde.
Mit `--stichtag` lässt sich ein fester Zeitpunkt setzen.

```bash
uv run python src/project_kropf_2027/create_synthetical.py
uv run python src/project_kropf_2027/create_synthetical.py --stichtag "2026-12-09 10:30"
```

Die Werte selbst hängen nur vom Seed ab, nicht vom Stichtag. Ein späterer Stichtag
deckt also nur weitere Messwerte auf.

## Ausführen

```bash
# Backtesting, Training und Prognose bis Ende Juli 2027
uv run python -m project_kropf_2027.main

# Datensatz prüfen und Prognose mit dem Vorjahr vergleichen
uv run python -m project_kropf_2027.validate
```

Ohne uv geht es nach `uv pip install -r requirements.txt` auch mit aktivierter `.venv`
und `python -m project_kropf_2027.main`.

**Laufzeit:** `main.py` brauchte auf einem Rechner mit 4 CPU-Kernen 33 Minuten und
rund 4 GB Arbeitsspeicher. Auf einem langsameren Laptop können es 2 bis 3 Stunden sein.

## Echte Messwerte aus zenon (SQL Server)

Statt der synthetischen Daten kann die Prognose mit echten Messwerten rechnen:
SPS → zenon → SQL Server → `sql_import.py` → Rohdaten-CSV → `main.py`.

**1. SQL Server einrichten.** SQL Server (Express reicht) und SQL Server Management Studio
installieren, für Python zusätzlich den *ODBC Driver 18 for SQL Server*. Dann
`sql/01_datenbank_anlegen.sql` in SSMS ausführen; es legt die Datenbank `zenondata` an, falls
sie noch fehlt. Der SQL-Login für zenon und Python braucht dort Rechte zum Anlegen von
Tabellen, Schreiben und Lesen; `db pruefen` zeigt sie an, `sql/03_rechte_zenon.sql` vergibt sie.

**2. zenon-Archiv auslagern.** Im zenon Editor unter Historian ein Archiv mit den Variablen
für Strom, Wasser, PV und Auslastung anlegen (Zyklus 1 oder 15 Minuten). In den
Archiveigenschaften die Auslagerung nach Ablauf der Speicherdauer auf SQL-Datenbank stellen,
als Provider den Microsoft OLE DB Provider für SQL Server wählen, Server und Datenbank
`zenondata` eintragen (einen Port schreibt man mit Komma: `192.168.1.10,1433`) und die
Verbindung testen. Ist die Option SQL-Datenbank ausgegraut,
fehlt das passende Lizenzmodul. Die Werte kommen erst beim Auslagern in der Datenbank an,
nicht schon beim Aufzeichnen.

**3. Abfrage und Konfiguration.** Nach dem Anlegen der Tabellen in zenon zeigt

```bash
uv run python -m project_kropf_2027.db tabellen
```

die Tabellen, die zenon angelegt hat: je Archiv `<Projekt>_<Archivkürzel>` mit den Messwerten
und `<Projekt>_VARIABLES` mit den Variablennamen. `sql/messwerte.sql` liest direkt daraus,
eingetragen ist das Archiv BR des Projekts ABSCHLUSSARBEIT_KROPF_032027; Werte mit dem
INVALID-Statusbit bleiben draußen. Für ein anderes Archiv dort die Tabellennamen anpassen.
`sql/02_view_messwerte.sql` braucht es nur, wenn man lieber über eine View liest.
Anschließend `config/datenbank.example.toml` nach `config/datenbank.toml` kopieren, den Server eintragen
und unter `[variablen]` die zenon-Variablennamen mit der Art der Werte (Zählerstand, Summe,
Leistung, Mittelwert). `config/datenbank.toml` ist in `.gitignore`; ein Passwort für einen
SQL-Login kommt in die Umgebungsvariable `KROPF_DB_PASSWORT`, nie in die Datei.

```bash
uv run python -m project_kropf_2027.db pruefen
```

**4. Import und Prognose (PowerShell):**

```powershell
uv run python -m project_kropf_2027.sql_import
$env:KROPF_CSV = "zenon_messwerte_15min.csv"
uv run python -m project_kropf_2027.main
uv run python -m project_kropf_2027.validate
```

Gut zu wissen:

- Die Kalenderspalten (Feiertage Bayern, Betriebsferien, Schicht 06–22 Uhr, Urlaubsanteil)
  entstehen nach denselben Regeln wie im Generator. Sobald der echte Schicht- und
  Urlaubsplan vorliegt, `kalender()` in `sql_import.py` anpassen.
- Die Zielgrößen sind frei wählbar: Jede Spalte unter `[variablen]`, die keine
  Einflussgröße (Auslastung, Wetter) ist, wird vorhergesagt. Unter `[summen]` lassen sich
  Summen mehrerer Zielgrößen als eigene Zielgröße anlegen. `sql_import.py` schreibt die
  Liste in eine gleichnamige `.json` neben die CSV; `data_pipeline.py` liest sie mit.
- Wetterspalten sind optional. Fehlen sie, rechnen NBEATSx und NHITS ohne sie.
- Lücken bis 60 Minuten werden linear geschlossen. Nach einer längeren Lücke beginnt die
  Historie erst danach; `main.py` braucht rund 8 Wochen lückenlose Historie.
- Für die neuen Pakete (`pyodbc`, `sqlalchemy`, `paho-mqtt`, `asyncua`) reicht
  `uv sync --inexact`. Das behält Pakete wie `ipykernel`, die von Hand in der `.venv`
  installiert wurden.

## Brunnen-Zisternen-Anlage: Shellys über MQTT

Die Pumpen von Brunnen und Zisterne hängen an Shelly-Strommessern. Die Werte laufen so:

Shelly → MQTT-Broker (HiveMQ) → `shelly_bridge.py` → OPC UA → zenon → Historian →
SQL Server → `sql_import.py` → Prognose

zenon 15 hat keinen fertigen MQTT-Treiber für Prozessvariablen. Die Brücke übersetzt
deshalb MQTT in OPC UA, das zenon mit dem Standardtreiber OPC UA Client (OPCUA32) liest.
Die Brücke liest nur, sie schaltet keine Pumpen.

**1. Broker.** HiveMQ Community Edition auf dem zenon-PC (Port 1883) oder HiveMQ Cloud
(Port 8883 mit TLS und Zugangsdaten).

**2. Shellys.** In der Weboberfläche jedes Shellys MQTT einschalten und den Broker eintragen.

- Gen2 und neuer (Plus, Pro, Gen3, Gen4): Präfix notieren (Standard ist die Geräte-ID,
  z. B. `shellyplus1pm-a8032ab12345`), Statusmeldungen über MQTT (`status_ntf`) und
  RPC-Benachrichtigungen (`rpc_ntf`) einschalten.
- Gen1: Die Themen beginnen mit `shellies/<geräte-id>`. Mit MQTT ist bei Gen1 die
  Shelly Cloud aus. Gen1 kann kein TLS, braucht also den lokalen Broker statt HiveMQ Cloud.

**3. Brücke.** `config/bridge.example.toml` nach `config/bridge.toml` kopieren und Broker,
Pumpen (Präfix, Generation, Kanal) sowie weitere Messwerte wie einen Wasserzähler eintragen.

```powershell
$env:KROPF_MQTT_PASSWORT = "..."   # nur bei einem Broker mit Anmeldung
uv run python -m project_kropf_2027.shelly_bridge
```

Die Brücke stellt einen OPC-UA-Server unter `opc.tcp://127.0.0.1:4840/kropf/` bereit, nur
auf diesem PC erreichbar und ohne Verschlüsselung. Je Pumpe gibt es `Leistung_W`,
`Energie_kWh`, `Laeuft`, `Online`, `Spannung_V`, `Strom_A`, `Temperatur_C` und
`Letzte_Meldung`, dazu `Gesamt.Leistung_W`, `Gesamt.Energie_kWh`, `Gesamt.Pumpen_an` und
die Messwerte. `Energie_kWh` läuft ohne Rücksprung weiter, auch wenn ein Shelly nach einem
Neustart bei 0 beginnt; die Versätze stehen in `data/bridge_zustand.json`. Gen2-Shellys
fragt die Brücke zusätzlich jede Minute per RPC ab. Für den Dauerbetrieb die Brücke über
die Windows-Aufgabenplanung beim Systemstart starten.

**4. zenon.** Treiber OPC UA Client (OPCUA32) anlegen, Server
`opc.tcp://127.0.0.1:4840/kropf/` ohne Sicherheitsrichtlinie, die Variablen unter `Brunnen`
durchsuchen und importieren. Im Historian ein Archiv mit den `Energie_kWh`-Zählern und dem
Wasserzähler anlegen (Zyklus 1 Minute) und wie oben in den SQL Server auslagern.

**5. Prognose.** In `config/datenbank.toml` die zenon-Namen der Zähler unter `[variablen]`
eintragen (`aggregation = "zaehler"`) und `strom_gesamt_kwh` unter `[summen]`; die Vorlage
zeigt das Muster. Dann wie oben `sql_import` und `main.py` starten. Vorhergesagt werden
Strom je Pumpe, Strom gesamt und Wasser.

## Ablauf (`main.py`)

1. **Daten laden und prüfen** (`data_pipeline.py`): lückenloses 15-Minuten-Raster in UTC,
   keine NaN oder negativen Werte in der Historie, Kalender- und Zyklusfeatures,
   Umbau ins Long-Format (`unique_id`, `ds`, `y`).
2. **Backtesting:** Rolling-Window-Cross-Validation mit 4 Fenstern à 7 Tage
   (672 Viertelstunden). Bestes Modell je Zielgröße nach MAE.
3. **Finales Training** auf der gesamten Historie. Eingabefenster 14 Tage
   (1344 Viertelstunden), Horizont 7 Tage.
4. **Rollout:** Wochenweise rekursive Prognose bis 31.07.2027. Wetter und Auslastung
   werden für die Zukunft aus Klimatologie bzw. Schichtprofil geschätzt.
5. **Plots und Monatssummen** in `outputs/`.

## Zielgrößen

| `unique_id` | Einheit | Beschreibung |
|---|---|---|
| `strom_kwh` | kWh je 15 min | Stromverbrauch |
| `wasser_m3` | m³ je 15 min | Wasserbedarf |
| `pv_kwh` | kWh je 15 min | PV-Erzeugung |

Die Monatsauswertung (`outputs/forecast_bis_juli_2027_monatssummen.csv`) rechnet auf
Stunden um: `mittelwert_h` und `maximum_h` sind kWh bzw. m³ pro Stunde.

## Ergebnisse (Lauf vom 09.12.2026, 15-Minuten-Daten)

**Backtesting** (4 Wochen, Horizont 7 Tage): NBEATS gewinnt bei allen drei Zielgrößen.

| Zielgröße | MAE je 15 min | sMAPE |
|---|---|---|
| Strom | 32,5 kWh | 4,9 % |
| Wasser | 0,18 m³ | 18,3 % |
| PV | 6,4 kWh | 40,0 % |

**Prognose bis Juli 2027:** Weil die Daten synthetisch sind, lassen sich die verdeckten
Zukunftswerte mit demselben Seed erzeugen und mit der Prognose vergleichen. Über den ganzen
Zeitraum liegt die Summe beim Strom 25 % zu niedrig, beim Wasser 45 % und bei PV 83 %.
Im Juli 2027 sind es beim Strom −58 % und beim Wasser −76 %. Der einfache Vorjahreswert
(gleiche Viertelstunde 52 Wochen vorher) hat einen etwa dreimal kleineren MAE.
`validate.py` markiert 17 von 24 Monatswerten mit mehr als 25 % Abweichung zum Vorjahr.

## Bekannte Schwächen

- Der rekursive Rollout über rund 34 Wochen sammelt Fehler auf. Die ersten ein bis zwei
  Wochen sind gut, danach driften Strom und Wasser nach unten. PV bleibt auf
  Dezember-Niveau und steigt im Frühjahr nicht an.
- NBEATS nutzt keine Kalenderdaten und erkennt deshalb Feiertage und Betriebsferien
  in der Zukunft nicht.
- Die Modellwahl basiert nur auf den letzten 4 Wochen vor dem Stichtag, also auf einem
  viel kürzeren Horizont als der eigentlichen Prognose.