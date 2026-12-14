"""
Verbindung zur SQL-Server-Datenbank, in die zenon die Archivdaten auslagert.

Die Einstellungen stehen in config/datenbank.toml (Vorlage: config/datenbank.example.toml).
Das Passwort eines SQL-Logins steht nie in der Datei, sondern in der
Umgebungsvariable KROPF_DB_PASSWORT. Mit Windows-Anmeldung braucht es kein Passwort.

Aufruf:
  uv run python -m project_kropf_2027.db pruefen     Verbindung testen
  uv run python -m project_kropf_2027.db tabellen    Tabellen, Views und Spalten auflisten
"""

import argparse
import os
import sys
import tomllib
from dataclasses import dataclass, fields
from pathlib import Path

import sqlalchemy as sa

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "config" / "datenbank.toml"
PASSWORT_ENV = "KROPF_DB_PASSWORT"
SYSTEM_SCHEMAS = {"sys", "INFORMATION_SCHEMA", "guest"}


@dataclass(frozen=True)
class DbEinstellungen:
    server: str = r"localhost\SQLEXPRESS"
    datenbank: str = "zenondata"
    treiber: str = "ODBC Driver 18 for SQL Server"
    windows_anmeldung: bool = True      # False: SQL-Login mit benutzer + KROPF_DB_PASSWORT
    benutzer: str = ""
    zertifikat_vertrauen: bool = True   # lokale Instanz mit selbstsigniertem Zertifikat
    url: str = ""                       # optional: fertige SQLAlchemy-URL, z. B. für Tests mit SQLite


def lade_konfiguration(pfad: Path = CONFIG_PATH) -> dict:
    """Liest config/datenbank.toml."""
    if not pfad.exists():
        raise FileNotFoundError(
            f"Konfiguration fehlt: {pfad}\n"
            "Kopiere config/datenbank.example.toml nach config/datenbank.toml "
            "und trage Server und Datenbank ein."
        )
    return tomllib.loads(pfad.read_text(encoding="utf-8-sig"))   # verträgt auch eine BOM


def einstellungen_aus(konfig: dict) -> DbEinstellungen:
    """Baut die Verbindungseinstellungen aus dem Abschnitt [verbindung]."""
    werte = konfig.get("verbindung", {})
    bekannt = {f.name for f in fields(DbEinstellungen)}
    unbekannt = set(werte) - bekannt
    if unbekannt:
        raise ValueError(f"Unbekannte Einträge in [verbindung]: {sorted(unbekannt)}")
    return DbEinstellungen(**werte)


def _odbc_wert(wert: str) -> str:
    """Setzt einen Wert für den ODBC-Verbindungstext in geschweifte Klammern."""
    return "{" + wert.replace("}", "}}") + "}"


def odbc_verbindungstext(e: DbEinstellungen) -> str:
    """ODBC-Verbindungstext für den Microsoft-ODBC-Treiber."""
    teile = [
        f"DRIVER={_odbc_wert(e.treiber)}",
        f"SERVER={e.server}",
        f"DATABASE={_odbc_wert(e.datenbank)}",
        "Encrypt=yes",
    ]
    if e.zertifikat_vertrauen:
        teile.append("TrustServerCertificate=yes")
    if e.windows_anmeldung:
        teile.append("Trusted_Connection=yes")
    else:
        passwort = os.environ.get(PASSWORT_ENV)
        if not e.benutzer or passwort is None:
            raise ValueError(
                f"SQL-Login braucht 'benutzer' in [verbindung] und das Passwort "
                f"in der Umgebungsvariable {PASSWORT_ENV}."
            )
        teile += [f"UID={_odbc_wert(e.benutzer)}", f"PWD={_odbc_wert(passwort)}"]
    return ";".join(teile)


def erstelle_engine(e: DbEinstellungen) -> sa.Engine:
    """SQLAlchemy-Engine für SQL Server (pyodbc) oder für eine fertige URL."""
    if e.url:
        return sa.create_engine(e.url)
    url = sa.engine.URL.create("mssql+pyodbc", query={"odbc_connect": odbc_verbindungstext(e)})
    return sa.create_engine(url)


def engine_aus_konfiguration(pfad: Path = CONFIG_PATH) -> sa.Engine:
    return erstelle_engine(einstellungen_aus(lade_konfiguration(pfad)))


def pruefen(engine: sa.Engine) -> None:
    """Baut eine Verbindung auf und gibt Server, Datenbank, Anmeldung und Rechte aus."""
    rechte = None
    with engine.connect() as conn:
        if engine.dialect.name == "mssql":
            version, datenbank, anmeldung = conn.execute(
                sa.text("SELECT @@VERSION, DB_NAME(), SUSER_SNAME()")
            ).one()
            rechte = _rechte(conn)
        else:
            version = f"{engine.dialect.name} (Testverbindung)"
            datenbank = engine.url.database
            anmeldung = "-"
    print("Verbindung OK")
    print(f"  Server:    {str(version).splitlines()[0]}")
    print(f"  Datenbank: {datenbank}")
    print(f"  Anmeldung: {anmeldung}")
    if rechte is None:
        return
    ja = {True: "ja", False: "nein"}
    print(f"  Standardschema: {rechte['standardschema']}")
    print(f"  Rollen:    {', '.join(rechte['rollen']) or 'keine'}")
    print("  Rechte im Schema dbo:")
    print(f"    lesen {ja[rechte['lesen']]}, schreiben {ja[rechte['schreiben']]}, "
          f"Tabellen anlegen {ja[rechte['tabellen']]}, Views anlegen {ja[rechte['views']]}")
    if not (rechte["tabellen"] and rechte["schreiben"]):
        print("  Hinweis: zenon braucht zum Auslagern 'Tabellen anlegen' und 'schreiben'.")
        print("           Ein Admin kann die Rechte mit sql/03_rechte_zenon.sql vergeben.")


def _rechte(conn: sa.Connection) -> dict | None:
    """Rollen und Rechte der Anmeldung in der aktuellen Datenbank (nur SQL Server)."""
    try:
        zeile = conn.execute(sa.text(
            "SELECT SCHEMA_NAME(), "
            "IS_ROLEMEMBER('db_owner'), IS_ROLEMEMBER('db_ddladmin'), "
            "IS_ROLEMEMBER('db_datawriter'), IS_ROLEMEMBER('db_datareader'), "
            "HAS_PERMS_BY_NAME('dbo', 'SCHEMA', 'SELECT'), "
            "HAS_PERMS_BY_NAME('dbo', 'SCHEMA', 'INSERT'), "
            "HAS_PERMS_BY_NAME(DB_NAME(), 'DATABASE', 'CREATE TABLE'), "
            "HAS_PERMS_BY_NAME(DB_NAME(), 'DATABASE', 'CREATE VIEW'), "
            "HAS_PERMS_BY_NAME('dbo', 'SCHEMA', 'ALTER')"
        )).one()
    except sa.exc.SQLAlchemyError:
        conn.rollback()
        return None
    schema, owner, ddl, writer, reader, lesen, schreiben, tabelle, view, schema_aendern = zeile
    rollen = [name for name, mitglied in [("db_owner", owner), ("db_ddladmin", ddl),
                                         ("db_datawriter", writer), ("db_datareader", reader)]
              if mitglied == 1]
    return {
        "standardschema": schema,
        "rollen": rollen,
        "lesen": bool(lesen),
        "schreiben": bool(schreiben),
        "tabellen": bool(tabelle) and bool(schema_aendern),
        "views": bool(view) and bool(schema_aendern),
    }


def tabellen(engine: sa.Engine) -> None:
    """Listet Tabellen und Views aller Schemas mit Spalten und Zeilenzahl auf.

    Hilft, die Tabellen zu finden, die zenon beim Auslagern angelegt hat.
    """
    insp = sa.inspect(engine)
    namen = []
    for schema in insp.get_schema_names():
        if schema in SYSTEM_SCHEMAS or schema.startswith("db_"):
            continue
        namen += [(schema, n, "Tabelle") for n in insp.get_table_names(schema=schema)]
        namen += [(schema, n, "View") for n in insp.get_view_names(schema=schema)]
    if not namen:
        print("Keine Tabellen oder Views gefunden. Hat zenon schon ausgelagert?")
        return
    with engine.connect() as conn:
        for schema, name, art in sorted(namen):
            try:
                spalten = insp.get_columns(name, schema=schema)
                anzahl = conn.execute(
                    sa.select(sa.func.count()).select_from(sa.table(name, schema=schema))
                ).scalar_one()
            except sa.exc.SQLAlchemyError as exc:
                conn.rollback()
                grund = str(getattr(exc, "orig", exc)).splitlines()[0][:150]
                print(f"{art} {schema}.{name}: nicht lesbar ({grund})")
                continue
            print(f"{art} {schema}.{name} ({anzahl:,} Zeilen)")
            for s in spalten:
                print(f"    {s['name']:<24} {s['type']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SQL-Server-Verbindung für project_kropf_2027")
    parser.add_argument("befehl", choices=["pruefen", "tabellen"])
    parser.add_argument("--config", type=Path, default=CONFIG_PATH, help="Pfad zur datenbank.toml")
    args = parser.parse_args(argv)
    try:
        engine = engine_aus_konfiguration(args.config)
        if args.befehl == "pruefen":
            pruefen(engine)
        else:
            tabellen(engine)
    except (FileNotFoundError, ValueError, sa.exc.SQLAlchemyError) as exc:
        print(f"FEHLER: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
