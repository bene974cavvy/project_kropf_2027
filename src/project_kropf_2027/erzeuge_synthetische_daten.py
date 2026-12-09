"""
Erzeugt einen SYNTHETISCHEN Stundendatensatz fÃ¼r eine Metallverarbeitungslinie:
Strom, Wasser und PV-Erzeugung mit externen Einflussfaktoren.

Achtung: Alle Betriebswerte sind simuliert. Es sind keine echten Daten eines
Herstellers. Das Wetter ist ein einfaches Klimamodell fÃ¼r Ingolstadt, keine Messung.

Zeitraum: 01.01.2024 bis 31.12.2027, stÃ¼ndlich.
Messwerte gibt es bis 27.11.2026 23:00. Danach sind nur Spalten gefÃ¼llt, die man
vorab kennt. ZielgrÃ¶ÃŸen und Wetter bleiben leer, wie in einer echten Prognose.

Spalten:
  ds, zeit_lokal, phase
  strom_kwh, wasser_m3, pv_kwh            ZielgrÃ¶ÃŸen (in der Zukunft leer)
  auslastung, temperatur_c, bewoelkung_anteil, globalstrahlung_wm2
                                          Produktion und Wetter (in der Zukunft leer)
  feiertag_by, betriebsferien, produktionsstunde, urlaubsanteil, wochentag
                                          vorab bekannt (wochentag: 0 = Montag)

ds ist UTC, damit es beim Zeitumstellen keine doppelten Stunden gibt.

BenÃ¶tigt: pandas, numpy, holidays
Aufruf:   python erzeuge_synthetische_daten.py
"""

import numpy as np
import pandas as pd
import holidays

SEED = 42
LAT, LON = 48.77, 11.43                     # ungefÃ¤hr Ingolstadt
TZ = "Europe/Berlin"
PV_KWP = 1800                               # angenommene PV-Leistung der Halle
PV_PR = 0.82                                # Performance Ratio
CUTOFF = pd.Timestamp("2026-11-27 23:00")   # letzter Messzeitpunkt (Ortszeit)
OUT = "SYNTHETISCH_metallverarbeitung_stunden_2024_2027.csv"


def betriebsferien(d: pd.Timestamp) -> bool:
    """WeihnachtsschlieÃŸung (24.12. bis 01.01.) und zwei Wochen SommerschlieÃŸung
    ab dem ersten Montag im August."""
    if (d.month == 12 and d.day >= 24) or (d.month == 1 and d.day == 1):
        return True
    start = pd.Timestamp(d.year, 8, 1)
    start += pd.Timedelta(days=(7 - start.weekday()) % 7)
    return start <= d < start + pd.Timedelta(days=14)


def main() -> None:
    rng = np.random.default_rng(SEED)

    # ---- Zeitachse ---------------------------------------------------------
    loc = pd.date_range(
        pd.Timestamp("2024-01-01 00:00", tz=TZ),
        pd.Timestamp("2027-12-31 23:00", tz=TZ),
        freq="h",
    )
    n = len(loc)
    loc_naive = loc.tz_localize(None)                  # Ortszeit ohne Zeitzone
    ds_utc = loc.tz_convert("UTC").tz_localize(None)   # eindeutige Zeitstempel
    actual = np.asarray(loc_naive <= CUTOFF)           # Messwerte vorhanden?
    hour = loc_naive.hour.to_numpy()
    doy = loc_naive.dayofyear.to_numpy()

    # ---- Kalender auf Tagesebene -------------------------------------------
    codes, days = pd.factorize(loc_naive.normalize())  # Tagesindex je Stunde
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

    # Auslastung: tÃ¤glicher AR(1)-Prozess
    eps = rng.normal(size=nd)
    z = np.zeros(nd)
    for t in range(1, nd):
        z[t] = 0.8 * z[t - 1] + 0.6 * eps[t]
    auslastung = np.clip(0.85 + 0.07 * z, 0.55, 1.0)

    # ---- Wetter (einfaches Klimamodell, keine Messung) ---------------------
    e_t = rng.normal(size=n)
    anom = np.zeros(n)
    for t in range(1, n):
        anom[t] = 0.985 * anom[t - 1] + 0.17 * e_t[t]
    temp = (9.5
            + 9.0 * np.sin(2 * np.pi * (doy - 105) / 365)   # Jahresgang
            + 4.0 * np.sin(2 * np.pi * (hour - 9) / 24)      # Tagesgang
            + 2.5 * anom)                                    # Wetterlagen

    e_c = rng.normal(size=n)
    cloud_latent = np.zeros(n)
    for t in range(1, n):
        cloud_latent[t] = 0.99 * cloud_latent[t - 1] + 0.141 * e_c[t]
    cloud_mean = 0.68 + 0.12 * np.cos(2 * np.pi * (doy - 15) / 365)   # Winter bewÃ¶lkter
    cloud = np.clip(cloud_mean + 0.3 * cloud_latent, 0.0, 1.0)

    # ---- Globalstrahlung aus Sonnenstand und BewÃ¶lkung ---------------------
    u_hour = ds_utc.hour.to_numpy() + ds_utc.minute.to_numpy() / 60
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
    ghi = ghi_clear * (1 - 0.75 * cloud ** 3.4)         # BewÃ¶lkungsdÃ¤mpfung
    pv = PV_KWP * ghi / 1000 * PV_PR * rng.normal(1, 0.01, n)

    # ---- Produktion, Strom, Wasser -----------------------------------------
    prod_day_h = d_prod[codes]
    prod_h = prod_day_h & (hour >= 6) & (hour < 22)    # Schichtbetrieb 06-22 Uhr
    u_h = auslastung[codes]
    urlaub_h = urlaub[codes]
    urlaub_plan_h = urlaub_plan[codes]

    heiz_kuehl = 22 * np.clip(14 - temp, 0, None) + 30 * np.clip(temp - 24, 0, None)
    hvac = heiz_kuehl * np.where(prod_day_h, 1.0, 0.5)  # auÃŸerhalb der Produktion halb so viel
    strom = (650 + 1900 * u_h * (1 - urlaub_h) * prod_h + hvac) * rng.lognormal(0, 0.03, n)

    kuehlwasser = 0.15 * np.clip(temp - 18, 0, None) * np.where(prod_day_h, 1.0, 0.3)
    wasser = (1.2 + 9.0 * u_h * (1 - urlaub_h) * prod_h + kuehlwasser) * rng.lognormal(0, 0.05, n)

    # ---- Ausgabe: in der Zukunft bleiben ZielgrÃ¶ÃŸen und Wetter leer --------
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

    df.to_csv(OUT, index=False, float_format="%.3f")
    jahr = df[df["zeit_lokal"].dt.year == 2025]
    print(f"{len(df):,} Zeilen nach {OUT} geschrieben.")
    print(f"PlausibilitÃ¤t 2025: Strom {jahr['strom_kwh'].sum() / 1e6:.1f} GWh, "
          f"Wasser {jahr['wasser_m3'].sum():,.0f} m3, "
          f"PV {jahr['pv_kwh'].sum() / 1e6:.2f} GWh")


if __name__ == "__main__":
    main()
