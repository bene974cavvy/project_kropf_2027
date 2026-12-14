"""
Erzeugt einen SYNTHETISCHEN Datensatz im 15-Minuten-Raster für eine
Metallverarbeitungslinie: Strom, Wasser und PV-Erzeugung mit externen Einflussfaktoren.

Achtung: Alle Betriebswerte sind simuliert. Es sind keine echten Daten eines
Herstellers. Das Wetter ist ein einfaches Klimamodell für Ingolstadt, keine Messung.

Zeitraum: 01.01.2024 bis 31.12.2027, alle 15 Minuten.
Messwerte gibt es bis zum Stichtag. Standard ist die letzte abgeschlossene
Viertelstunde beim Aufruf (Ortszeit). Danach sind nur Spalten gefüllt, die man
vorab kennt. Zielgrößen und Wetter bleiben leer, wie in einer echten Prognose.

Jede Zeile beschreibt die Viertelstunde ab ds (ds = Beginn des Intervalls).

Spalten:
  ds, zeit_lokal, phase
  strom_kwh, wasser_m3, pv_kwh            Zielgrößen je Viertelstunde (in der Zukunft leer)
                                          strom_kwh, pv_kwh: kWh pro 15 min, wasser_m3: m³ pro 15 min
  auslastung, temperatur_c, bewoelkung_anteil, globalstrahlung_wm2
                                          Produktion und Wetter (in der Zukunft leer)
  feiertag_by, betriebsferien, produktionsstunde, urlaubsanteil, wochentag
                                          vorab bekannt (wochentag: 0 = Montag)

ds ist UTC, damit es beim Zeitumstellen keine doppelten Zeitstempel gibt.

Benötigt: pandas, numpy, holidays
Aufruf:   uv run python src/project_kropf_2027/create_synthetical.py
          uv run python src/project_kropf_2027/create_synthetical.py --stichtag "2026-12-09 10:30"
Schreibt nach data/raw/ im Projektordner.
"""

import argparse
from pathlib import Path

import holidays
import numpy as np
import pandas as pd

SEED = 42
LAT, LON = 48.77, 11.43                     # ungefähr Ingolstadt
TZ = "Europe/Berlin"
PV_KWP = 1800                               # angenommene PV-Leistung der Halle
PV_PR = 0.82                                # Performance Ratio
FREQ = "15min"
DT_H = pd.Timedelta(FREQ) / pd.Timedelta(hours=1)   # Intervalllänge in h (0,25)
OUT_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"
OUT_NAME = "synthetical_metallverarbeitung_15min_2024_2027.csv"

def letzte_volle_viertelstunde() -> pd.Timestamp:
    """Beginn der letzten abgeschlossenen Viertelstunde in Ortszeit (ohne Zeitzone)."""
    jetzt = pd.Timestamp.now(tz=TZ).tz_localize(None)
    return jetzt.floor(FREQ) - pd.Timedelta(FREQ)


def ar1_parameter(phi_stunde: float, sigma_stunde: float) -> tuple[float, float]:
    """Rechnet einen stündlichen AR(1)-Prozess auf das 15-Minuten-Raster um.

    Die Erhaltungsneigung pro Stunde und die stationäre Varianz bleiben gleich,
    damit Wetterlagen genauso lange dauern und genauso stark schwanken wie vorher.
    """
    phi = phi_stunde ** DT_H
    var_stationaer = sigma_stunde ** 2 / (1 - phi_stunde ** 2)
    sigma = np.sqrt(var_stationaer * (1 - phi ** 2))
    return phi, sigma


def betriebsferien(d: pd.Timestamp) -> bool:
    """Weihnachtsschließung (24.12. bis 01.01.) und zwei Wochen Sommerschließung
    ab dem ersten Montag im August."""
    if (d.month == 12 and d.day >= 24) or (d.month == 1 and d.day == 1):
        return True # Weihnachten bis Neujahr
    start = pd.Timestamp(d.year, 8, 1) # 1. August
    start += pd.Timedelta(days=(7 - start.weekday()) % 7) # ersten Montag suchen
    return start <= d < start + pd.Timedelta(days=14) # 2 Wochen ab sofort


def erzeuge(stichtag: pd.Timestamp) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)

    # ---- Zeitachse ---------------------------------------------------------
    loc = pd.date_range(
        pd.Timestamp("2024-01-01 00:00", tz=TZ),
        pd.Timestamp("2027-12-31 23:45", tz=TZ),
        freq=FREQ,
    )
    n = len(loc)
    loc_naive = loc.tz_localize(None)                  # Ortszeit ohne Zeitzone
    ds_utc = loc.tz_convert("UTC").tz_localize(None)   # eindeutige Zeitstempel
    actual = np.asarray(loc_naive <= stichtag)         # Messwerte vorhanden?
    hour = loc_naive.hour.to_numpy()
    stunde_dez = hour + loc_naive.minute.to_numpy() / 60   # z. B. 9.25 für 09:15
    doy = loc_naive.dayofyear.to_numpy()

    # ---- Kalender auf Tagesebene -------------------------------------------
    codes, days = pd.factorize(loc_naive.normalize())  # Tagesindex je Viertelstunde
    nd = len(days)
    bayern = holidays.country_holidays("DE", subdiv="BY", years=list(range(2024, 2028)))
    d_feiertag = np.array([d.date() in bayern for d in days])
    d_betrieb = np.array([betriebsferien(d) for d in days])
    d_wochentag = days.dayofweek.to_numpy()
    d_doy = days.dayofyear.to_numpy()
    d_prod = (d_wochentag < 5) & ~d_feiertag & ~d_betrieb   # Produktionstag

    # Urlaub: Erwartung mit Sommer- und Weihnachtsspitze, plus Tagesschwankung
    urlaub_plan = np.clip(
        0.04
        + 0.10 * np.exp(-0.5 * ((d_doy - 218) / 16) ** 2)
        + 0.18 * np.exp(-0.5 * ((d_doy - 357) / 4) ** 2),
        0.0, 0.4,
    )
    urlaub = np.clip(urlaub_plan + rng.normal(0, 0.02, nd), 0.0, 0.4)

    # Auslastung: täglicher AR(1)-Prozess
    eps = rng.normal(size=nd)
    z = np.zeros(nd)
    for t in range(1, nd):
        z[t] = 0.8 * z[t - 1] + 0.6 * eps[t]
    auslastung = np.clip(0.85 + 0.07 * z, 0.55, 1.0)

    # ---- Wetter (einfaches Klimamodell, keine Messung) ---------------------
    phi_t, sigma_t = ar1_parameter(0.985, 0.17)
    e_t = rng.normal(size=n)
    anom = np.zeros(n)
    for t in range(1, n):
        anom[t] = phi_t * anom[t - 1] + sigma_t * e_t[t]
    temp = (9.5
            + 9.0 * np.sin(2 * np.pi * (doy - 105) / 365)       # Jahresgang
            + 4.0 * np.sin(2 * np.pi * (stunde_dez - 9) / 24)    # Tagesgang
            + 2.5 * anom)                                        # Wetterlagen

    phi_c, sigma_c = ar1_parameter(0.99, 0.141)
    e_c = rng.normal(size=n)
    cloud_latent = np.zeros(n)
    for t in range(1, n):
        cloud_latent[t] = phi_c * cloud_latent[t - 1] + sigma_c * e_c[t]
    cloud_mean = 0.68 + 0.12 * np.cos(2 * np.pi * (doy - 15) / 365)   # Winter bewölkter
    cloud = np.clip(cloud_mean + 0.3 * cloud_latent, 0.0, 1.0)

    # ---- Globalstrahlung aus Sonnenstand und Bewölkung ---------------------
    # Sonnenstand in der Mitte der Viertelstunde (ds + 7,5 min)
    u_hour = ds_utc.hour.to_numpy() + (ds_utc.minute.to_numpy() + 7.5) / 60
    doy_utc = ds_utc.dayofyear.to_numpy()
    B = np.deg2rad(360 / 365 * (doy_utc - 81))
    eot_min = 9.87 * np.sin(2 * B) - 7.53 * np.cos(B) - 1.5 * np.sin(B)  # Zeitgleichung
    solar_t = u_hour + LON / 15 + eot_min / 60
    hour_angle = np.deg2rad(15 * (solar_t - 12))
    decl = np.deg2rad(23.45 * np.sin(np.deg2rad(360 / 365 * (284 + doy_utc))))
    lat = np.deg2rad(LAT)
    sin_elev = (np.sin(lat) * np.sin(decl)
                + np.cos(lat) * np.cos(decl) * np.cos(hour_angle))
    ghi_clear = 1000 * np.clip(sin_elev, 0.0, None) ** 1.15
    ghi = ghi_clear * (1 - 0.75 * cloud ** 3.4)         # Bewölkungsdämpfung
    # Leistung in kW mal Intervalllänge in h = Energie in kWh je Viertelstunde
    pv = PV_KWP * ghi / 1000 * PV_PR * DT_H * rng.normal(1, 0.01, n)

    # ---- Produktion, Strom, Wasser -----------------------------------------
    prod_day_h = d_prod[codes]
    prod_h = prod_day_h & (hour >= 6) & (hour < 22)    # Schichtbetrieb 06-22 Uhr
    u_h = auslastung[codes]
    urlaub_h = urlaub[codes]
    urlaub_plan_h = urlaub_plan[codes]

    # Leistungen in kW bzw. m³/h, danach auf die Viertelstunde umgerechnet
    heiz_kuehl = 22 * np.clip(14 - temp, 0, None) + 30 * np.clip(temp - 24, 0, None)
    hvac = heiz_kuehl * np.where(prod_day_h, 1.0, 0.5)  # außerhalb der Produktion halb so viel
    strom = (650 + 1900 * u_h * (1 - urlaub_h) * prod_h + hvac) * DT_H * rng.lognormal(0, 0.03, n)

    kuehlwasser = 0.15 * np.clip(temp - 18, 0, None) * np.where(prod_day_h, 1.0, 0.3)
    wasser = (1.2 + 9.0 * u_h * (1 - urlaub_h) * prod_h + kuehlwasser) * DT_H * rng.lognormal(0, 0.05, n)

    # ---- Ausgabe: in der Zukunft bleiben Zielgrößen und Wetter leer --------
    def messwert(x):
        return np.where(actual, x, np.nan)

    df = pd.DataFrame({
        "ds": ds_utc,
        "zeit_lokal": loc_naive,
        "phase": np.where(actual, "historisch", "zukunft"),
        "strom_kwh": messwert(strom),
        "wasser_m3": messwert(wasser),
        "pv_kwh": messwert(pv),
        "auslastung": messwert(u_h),
        "temperatur_c": messwert(temp),
        "bewoelkung_anteil": messwert(cloud),
        "globalstrahlung_wm2": messwert(ghi),
        "feiertag_by": d_feiertag[codes].astype(int),
        "betriebsferien": d_betrieb[codes].astype(int),
        "produktionsstunde": prod_h.astype(int),
        "urlaubsanteil": np.where(actual, urlaub_h, urlaub_plan_h),
        "wochentag": d_wochentag[codes],
    })
    assert df["ds"].is_unique
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--stichtag",
        help="Letzter Messzeitpunkt in Ortszeit, z. B. '2026-12-09 10:30'. "
             "Standard: letzte abgeschlossene Viertelstunde.",
    )
    parser.add_argument("--out", type=Path, default=OUT_DIR / OUT_NAME, help="Zieldatei (CSV)")
    args = parser.parse_args()

    stichtag = pd.Timestamp(args.stichtag).floor(FREQ) if args.stichtag else letzte_volle_viertelstunde()
    df = erzeuge(stichtag)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False, float_format="%.3f")

    hist = df[df["phase"] == "historisch"]
    jahr = df[df["zeit_lokal"].dt.year == 2025]
    print(f"{len(df):,} Zeilen ({FREQ}) nach {args.out} geschrieben.")
    print(f"Messwerte bis {hist['zeit_lokal'].iloc[-1]:%d.%m.%Y %H:%M} Ortszeit "
          f"({len(hist):,} Zeilen historisch).")
    print(f"Plausibilität 2025: Strom {jahr['strom_kwh'].sum() / 1e6:.1f} GWh, "
          f"Wasser {jahr['wasser_m3'].sum():,.0f} m3, "
          f"PV {jahr['pv_kwh'].sum() / 1e6:.2f} GWh")


if __name__ == "__main__":
    main()
