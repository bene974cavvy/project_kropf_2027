"""
Holt die zenon-Messwerte aus SQL Server und schreibt sie als Rohdaten-CSV im
selben Format wie der Generator: 15-Minuten-Raster, ds in UTC, phase,
Zielgrößen, Messgrößen und Kalenderspalten bis Ende 2027.

Welche zenon-Variable zu welcher Spalte gehört, steht in config/datenbank.toml
im Abschnitt [variablen]; Summen mehrerer Spalten (z. B. Strom aller Pumpen) im
Abschnitt [summen]. Die Abfrage selbst steht in sql/messwerte.sql und muss die
Spalten zeit_utc, variable und wert liefern. Neben die CSV schreibt das Skript eine
gleichnamige .json-Datei mit den Zielgrößen; data_pipeline.py liest sie mit.

Aufruf:
  uv run python -m project_kropf_2027.sql_import
Danach die Prognose auf diese Datei umstellen (PowerShell):
  $env:KROPF_CSV = "zenon_messwerte_15min.csv"
  uv run python -m project_kropf_2027.main
"""

import argparse
import json
import re
import sys
from pathlib import Path

import holidays
import numpy as np
import pandas as pd
import sqlalchemy as sa

from project_kropf_2027.create_synthetical import TZ, betriebsferien
from project_kropf_2027.data_pipeline import BASE_FUTR_EXOG, BASE_HIST_EXOG, FREQ, STEP
from project_kropf_2027.db import CONFIG_PATH, PROJECT_ROOT, einstellungen_aus, erstelle_engine, lade_konfiguration

AGGREGATIONEN = {"zaehler", "summe", "leistung", "mittel", "letzter"}
NAME_SPALTE = re.compile(r"^[a-z][a-z0-9_]*$")
STUNDEN_JE_SCHRITT = STEP / pd.Timedelta(hours=1)    # 0,25
MIN_TAGE_HISTORIE = 56   # 14 Tage Eingabefenster + 7 Tage Training + 7 Tage Validierung + 4 x 7 Tage Backtesting


def lese_abfrage_konfig(konfig: dict) -> dict:
    a = konfig.get("abfrage", {})
    return {
        "sql_datei": PROJECT_ROOT / a.get("sql_datei", "sql/messwerte.sql"),
        "start": pd.Timestamp(a.get("start", "2024-01-01 00:00")),      # Ortszeit
        "ende": pd.Timestamp(a.get("ende", "2027-12-31 23:45")),        # Ortszeit, Ende der Zukunft
        "luecke_max_min": int(a.get("luecke_max_min", 60)),
        "ausgabe": PROJECT_ROOT / "data" / "raw" / a.get("ausgabe", "zenon_messwerte_15min.csv"),
    }


def lese_variablen(konfig: dict) -> dict[str, dict]:
    """Abschnitt [variablen]: Spalte -> {zenon, aggregation, zeitstempel}.

    Spalten mit den Namen der gemessenen Einflussgrößen (auslastung, temperatur_c,
    bewoelkung_anteil, globalstrahlung_wm2) gehen als Einflussgrößen ins Modell,
    alle anderen sind Zielgrößen, die vorhergesagt werden.
    """
    variablen = konfig.get("variablen", {})
    for spalte, eintrag in variablen.items():
        if not NAME_SPALTE.match(spalte):
            raise ValueError(f"[variablen] {spalte}: nur Kleinbuchstaben, Ziffern und _ erlaubt")
        if eintrag.get("aggregation") not in AGGREGATIONEN:
            raise ValueError(f"[variablen] {spalte}: aggregation muss eine von {sorted(AGGREGATIONEN)} sein")
        if not eintrag.get("zenon"):
            raise ValueError(f"[variablen] {spalte}: zenon-Variablenname fehlt")
        if eintrag.get("zeitstempel", "beginn") not in {"beginn", "ende"}:
            raise ValueError(f"[variablen] {spalte}: zeitstempel muss 'beginn' oder 'ende' sein")
    if not [s for s in variablen if s not in BASE_HIST_EXOG]:
        raise ValueError("[variablen] enthält keine Zielgröße")
    return variablen


def lese_summen(konfig: dict, variablen: dict[str, dict]) -> dict[str, list[str]]:
    """Abschnitt [summen]: neue Zielgröße = Summe mehrerer Zielgrößen."""
    summen = konfig.get("summen", {})
    for name, teile in summen.items():
        if not NAME_SPALTE.match(name) or name in variablen or name in BASE_HIST_EXOG:
            raise ValueError(f"[summen] {name}: ungültiger oder schon vergebener Name")
        if not isinstance(teile, list) or len(teile) < 2:
            raise ValueError(f"[summen] {name}: Liste mit mindestens zwei Zielgrößen erwartet")
        fehlt = [t for t in teile if t not in variablen or t in BASE_HIST_EXOG]
        if fehlt:
            raise ValueError(f"[summen] {name}: keine Zielgrößen aus [variablen]: {fehlt}")
    return summen


def lade_messwerte(engine: sa.Engine, sql_datei: Path, start_utc: pd.Timestamp,
                   ende_utc: pd.Timestamp, namen: list[str]) -> pd.DataFrame:
    """Führt sql/messwerte.sql aus. Ergebnis: zeit_utc (ohne Zeitzone), variable, wert."""
    sql = sql_datei.read_text(encoding="utf-8-sig")
    # Kommentarzeilen entfernen: SQLAlchemy würde Doppelpunkte darin als Platzhalter lesen
    sql = "\n".join(z for z in sql.splitlines() if not z.lstrip().startswith("--"))
    stmt = sa.text(sql)
    params = {"start": start_utc.to_pydatetime(), "ende": ende_utc.to_pydatetime()}
    if ":namen" in sql:
        stmt = stmt.bindparams(sa.bindparam("namen", expanding=True))
        params["namen"] = namen
    with engine.connect() as conn:
        df = pd.read_sql(stmt, conn, params=params)
    erwartet = {"zeit_utc", "variable", "wert"}
    if not erwartet <= set(df.columns):
        raise ValueError(f"{sql_datei.name} muss die Spalten {sorted(erwartet)} liefern, "
                         f"geliefert wurden {list(df.columns)}")
    zeit = pd.to_datetime(df["zeit_utc"])
    if zeit.dt.tz is not None:
        zeit = zeit.dt.tz_convert("UTC").dt.tz_localize(None)
    return pd.DataFrame({"zeit_utc": zeit, "variable": df["variable"].astype(str),
                         "wert": pd.to_numeric(df["wert"], errors="coerce")})


def zaehler_verbrauch(werte: pd.Series, luecke_max: pd.Timedelta) -> pd.Series:
    """Verbrauch je Viertelstunde aus einem Zählerstand (Index = Beginn der Viertelstunde).

    Der Stand wird an den Grenzen jeder Viertelstunde linear interpoliert,
    Verbrauch = Stand am Ende minus Stand am Beginn. Liegen zwei Messungen weiter
    als luecke_max auseinander, wird dazwischen nicht interpoliert.
    """
    s = werte.dropna().sort_index()
    s.index = pd.DatetimeIndex(s.index).as_unit("ns")
    s = s[~s.index.duplicated(keep="last")]
    if len(s) < 2:
        return pd.Series(dtype=float)
    grenzen = pd.date_range(s.index.min().ceil(FREQ), s.index.max().floor(FREQ), freq=FREQ).as_unit("ns")
    if len(grenzen) < 2:
        return pd.Series(dtype=float)
    t = s.index.asi8
    g = grenzen.asi8
    stand = np.interp((g - t[0]) / 1e9, (t - t[0]) / 1e9, s.to_numpy(dtype=float))
    rechts = np.searchsorted(t, g, side="left")          # erste Messung zum Zeitpunkt der Grenze oder danach
    links = np.maximum(rechts - 1, 0)
    exakt = t[rechts] == g
    stand = np.where(exakt | (t[rechts] - t[links] <= luecke_max.value), stand, np.nan)
    stand = pd.Series(stand, index=grenzen)
    verbrauch = (stand.shift(-1) - stand).iloc[:-1]
    return verbrauch.where(verbrauch >= 0)               # Zählerwechsel oder Rücksprung -> Lücke


def auf_raster(werte: pd.Series, aggregation: str, luecke_max: pd.Timedelta) -> pd.Series:
    """Fasst die Rohwerte einer Variable je Viertelstunde zusammen (Index = Beginn)."""
    if aggregation == "zaehler":
        return zaehler_verbrauch(werte, luecke_max)
    gruppen = werte.sort_index().resample(FREQ, label="left", closed="left")
    if aggregation == "summe":
        return gruppen.sum(min_count=1)
    if aggregation == "leistung":                # kW bzw. m³/h -> kWh bzw. m³ je Viertelstunde
        return gruppen.mean() * STUNDEN_JE_SCHRITT
    if aggregation == "mittel":
        return gruppen.mean()
    return gruppen.last()                        # "letzter"


def kalender(ds_utc: pd.DatetimeIndex) -> pd.DataFrame:
    """Vorab bekannte Spalten, nach denselben Regeln wie der Generator.

    Schichtbetrieb 06-22 Uhr an Werktagen ohne Feiertag und Betriebsferien.
    Urlaubsanteil: Planwert ohne Zufallsschwankung. An den echten Schicht- und
    Urlaubsplan anpassen, sobald er vorliegt.
    """
    lokal = ds_utc.tz_localize("UTC").tz_convert(TZ).tz_localize(None)
    tage = lokal.normalize()
    jahre = list(range(lokal.year.min(), lokal.year.max() + 1))
    bayern = holidays.country_holidays("DE", subdiv="BY", years=jahre)
    eindeutig = pd.DatetimeIndex(tage.unique())
    feiertag = pd.Series([d.date() in bayern for d in eindeutig], index=eindeutig)
    ferien = pd.Series([betriebsferien(d) for d in eindeutig], index=eindeutig)
    d_feiertag = feiertag.reindex(tage).to_numpy()
    d_ferien = ferien.reindex(tage).to_numpy()
    wochentag = lokal.day_of_week.to_numpy()
    produktionstag = (wochentag < 5) & ~d_feiertag & ~d_ferien
    stunde = lokal.hour.to_numpy()
    doy = lokal.day_of_year.to_numpy()
    urlaub_plan = np.clip(
        0.04
        + 0.10 * np.exp(-0.5 * ((doy - 218) / 16) ** 2)
        + 0.18 * np.exp(-0.5 * ((doy - 357) / 4) ** 2),
        0.0, 0.4,
    )
    return pd.DataFrame({
        "zeit_lokal": lokal,
        "feiertag_by": d_feiertag.astype(int),
        "betriebsferien": d_ferien.astype(int),
        "produktionsstunde": (produktionstag & (stunde >= 6) & (stunde < 22)).astype(int),
        "urlaubsanteil": urlaub_plan,
        "wochentag": wochentag,
    }, index=ds_utc)


def baue_rohdaten(messwerte: pd.DataFrame, variablen: dict[str, dict], start_lokal: pd.Timestamp,
                  ende_lokal: pd.Timestamp, luecke_max_min: int, summen: dict[str, list[str]] | None = None,
                  ) -> tuple[pd.DataFrame, list[str], list[str], list[str]]:
    """Langes Format aus SQL -> Rohdaten wie vom Generator.

    Gibt die Rohdaten, Hinweise, die Zielgrößen und die gemessenen Einflussgrößen zurück.
    """
    hinweise: list[str] = []
    summen = summen or {}
    ziele = [s for s in variablen if s not in BASE_HIST_EXOG] + list(summen)
    gefunden = set(messwerte["variable"].unique())
    fehlen = {sp: e["zenon"] for sp, e in variablen.items() if e["zenon"] not in gefunden}
    if fehlen:
        vorhanden = ", ".join(sorted(gefunden)[:30]) or "keine"
        raise ValueError(f"Keine Werte für {fehlen}. Gefundene Variablen: {vorhanden}")

    luecke_max = pd.Timedelta(minutes=luecke_max_min)
    spalten = {}
    for spalte, eintrag in variablen.items():
        teil = messwerte.loc[messwerte["variable"] == eintrag["zenon"]].set_index("zeit_utc")["wert"]
        if eintrag.get("zeitstempel", "beginn") == "ende" and eintrag["aggregation"] != "zaehler":
            teil.index = teil.index - pd.Timedelta(microseconds=1)   # Wert gehört zur Viertelstunde davor
        reihe = auf_raster(teil, eintrag["aggregation"], luecke_max)
        reihe.index = pd.DatetimeIndex(reihe.index).as_unit("ns")
        spalten[spalte] = reihe
    gemessen = pd.DataFrame(spalten).sort_index()

    # Nur vollständige Viertelstunden: die angebrochene letzte fällt weg
    letzter_zeitpunkt = messwerte["zeit_utc"].max()
    gemessen = gemessen[gemessen.index + STEP <= letzter_zeitpunkt + pd.Timedelta(seconds=1)]

    # Kurze Lücken linear schließen
    limit = max(luecke_max_min // 15, 0)
    if limit:
        gemessen = gemessen.interpolate(method="linear", limit=limit, limit_area="inside")
    for name, teile in summen.items():                        # nur, wenn alle Teile vorliegen
        gemessen[name] = gemessen[teile].sum(axis=1, min_count=len(teile))

    # Stichtag: letzte Viertelstunde, in der alle Zielgrößen vorliegen
    vollstaendig = gemessen[ziele].notna().all(axis=1)
    if not vollstaendig.any():
        raise ValueError("Keine Viertelstunde, in der alle Zielgrößen Werte haben.")
    stichtag = vollstaendig[vollstaendig].index.max()
    historie = gemessen.loc[:stichtag]

    # Am Anfang fehlende Werte still abschneiden (z. B. erster Zählerstand fehlt)
    historie = historie.loc[vollstaendig[vollstaendig].index.min():]

    # Längere Lücken: Historie beginnt nach der letzten Lücke einer Zielgröße
    luecken = historie[ziele].isna().any(axis=1)
    if luecken.any():
        neu_start = luecken[luecken].index.max() + STEP
        tage = (neu_start - historie.index.min()) / pd.Timedelta(days=1)
        hinweise.append(f"Lücke länger als {luecke_max_min} min bis {neu_start} UTC: "
                        f"Historie beginnt erst dort ({tage:.1f} Tage weggelassen).")
        historie = historie.loc[neu_start:]

    start_utc = pd.Timestamp(start_lokal).tz_localize(TZ).tz_convert("UTC").tz_localize(None)
    beginn = max(historie.index.min(), start_utc.floor(FREQ))
    historie = historie.loc[beginn:]
    tage_historie = (stichtag + STEP - beginn) / pd.Timedelta(days=1)
    if tage_historie < MIN_TAGE_HISTORIE:
        hinweise.append(f"Nur {tage_historie:.1f} Tage lückenlose Historie. main.py braucht rund "
                        f"{MIN_TAGE_HISTORIE} Tage (14 Tage Eingabe, 4 Wochen Backtesting, Training).")
    ende_utc = pd.Timestamp(ende_lokal).tz_localize(TZ).tz_convert("UTC").tz_localize(None)
    if ende_utc <= stichtag:
        raise ValueError(f"[abfrage] ende ({ende_lokal}) liegt nicht nach dem letzten Messwert.")

    raster = pd.date_range(beginn, ende_utc, freq=FREQ).as_unit("ns")
    df = kalender(raster)
    df.insert(1, "phase", np.where(raster <= stichtag, "historisch", "zukunft"))
    hist_spalten = [c for c in BASE_HIST_EXOG if c in variablen]
    for spalte in [*ziele, *hist_spalten]:
        df[spalte] = historie[spalte].reindex(raster)          # Zukunft bleibt leer
    fehlende_hist = [c for c in BASE_HIST_EXOG if c not in variablen]
    if fehlende_hist:
        hinweise.append(f"Ohne Messung, deshalb nicht im Modell: {', '.join(fehlende_hist)}")

    df.index.name = "ds"
    df = df.reset_index()
    reihenfolge = ["ds", "zeit_lokal", "phase", *ziele, *hist_spalten, *BASE_FUTR_EXOG]
    return df[reihenfolge], hinweise, ziele, hist_spalten


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="zenon-Messwerte aus SQL Server als Rohdaten-CSV")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH, help="Pfad zur datenbank.toml")
    args = parser.parse_args(argv)
    try:
        konfig = lade_konfiguration(args.config)
        abfrage = lese_abfrage_konfig(konfig)
        variablen = lese_variablen(konfig)
        summen = lese_summen(konfig, variablen)
        engine = erstelle_engine(einstellungen_aus(konfig))

        start_utc = abfrage["start"].tz_localize(TZ).tz_convert("UTC").tz_localize(None)
        jetzt_utc = pd.Timestamp.now(tz="UTC").tz_localize(None)
        namen = sorted({e["zenon"] for e in variablen.values()})
        print(f"Lade {len(namen)} zenon-Variablen ab {abfrage['start']:%d.%m.%Y} ...")
        messwerte = lade_messwerte(engine, abfrage["sql_datei"], start_utc, jetzt_utc, namen)
        print(f"  {len(messwerte):,} Werte gelesen")

        df, hinweise, ziele, hist_spalten = baue_rohdaten(
            messwerte, variablen, abfrage["start"], abfrage["ende"], abfrage["luecke_max_min"], summen)
    except (FileNotFoundError, ValueError, sa.exc.SQLAlchemyError) as exc:
        print(f"FEHLER: {exc}")
        return 1

    abfrage["ausgabe"].parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(abfrage["ausgabe"], index=False, float_format="%.3f")
    begleit = abfrage["ausgabe"].with_suffix(".json")
    begleit.write_text(json.dumps({"ziele": ziele, "hist_exog": hist_spalten,
                                   "erzeugt": pd.Timestamp.now(tz=TZ).isoformat(timespec="seconds")},
                                  indent=1, ensure_ascii=False), encoding="utf-8")
    hist = df[df["phase"] == "historisch"]
    print(f"{len(df):,} Zeilen ({FREQ}) nach {abfrage['ausgabe']} geschrieben.")
    print(f"Messwerte von {hist['zeit_lokal'].iloc[0]:%d.%m.%Y %H:%M} bis "
          f"{hist['zeit_lokal'].iloc[-1]:%d.%m.%Y %H:%M} Ortszeit ({len(hist):,} Viertelstunden).")
    print(f"Zielgrößen: {', '.join(ziele)}")
    for h in hinweise:
        print(f"Hinweis: {h}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
