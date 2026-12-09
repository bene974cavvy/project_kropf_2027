# project-kropf-2027

Prognose von Stromverbrauch, Wasserbedarf und PV-Erzeugung für eine
Metallverarbeitungslinie im 15-Minuten-Raster, bis Ende Juli 2027.
Verwendet werden die NeuralForecast-Modelle NBEATS, NBEATSx und NHITS.

> **Hinweis:** Der Datensatz ist **synthetisch** und wird von `erzeuge_synthetische_daten.py`
> erzeugt. Die Betriebswerte sind simuliert, das Wetter ist ein einfaches Klimamodell für
> Ingolstadt. Es gibt einen Wert je Viertelstunde. Messwerte reichen bis zum Stichtag beim
> Erzeugen (aktuell 09.12.2026, 10:30 Uhr Ortszeit). Danach sind nur Spalten gefüllt, die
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
│       ├── data_pipeline.py               Laden, Prüfen, Features, Long-Format
│       ├── erzeuge_synthetische_daten.py  Erzeugt den Datensatz
│       ├── main.py                        Backtesting, Training, Prognose, Plots
│       └── validate.py                    Datensatz prüfen, Prognose mit Vorjahr vergleichen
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

Das Skript schreibt `data/raw/SYNTHETISCH_metallverarbeitung_15min_2024_2027.csv`.
Ohne Angabe reichen die Messwerte bis zur letzten abgeschlossenen Viertelstunde.
Mit `--stichtag` lässt sich ein fester Zeitpunkt setzen.

```bash
uv run python src/project_kropf_2027/erzeuge_synthetische_daten.py
uv run python src/project_kropf_2027/erzeuge_synthetische_daten.py --stichtag "2026-12-09 10:30"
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
