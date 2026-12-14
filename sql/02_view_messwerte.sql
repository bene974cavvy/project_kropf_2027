-- View, aus der die Prognose liest: eine Zeile je Messwert (zeit_utc, variable, wert).
--
-- Laut zenon-Handbuch (Historian) legt zenon beim Auslagern je Archiv eine Datentabelle
-- <Projektname>_<Archivkürzel> an, mit den Spalten VARIABLE (Variablen-ID), CALCULATION,
-- TIMESTAMP_S (UNIX-Zeit, UTC), TIMESTAMP_MS, VALUE und STATUS, dazu die Tabelle
-- <Projektname>_VARIABLES mit den Variablennamen.
--
-- Vor dem Ausführen anpassen und mit
--   uv run python -m project_kropf_2027.db tabellen
-- gegen die echten Tabellen prüfen:
--   KROPF_MW      -> Name der Datentabelle des Archivs
--   KROPF_VARIABLES -> Name der Variablentabelle
--   ID_SPALTE, NAME_SPALTE -> Spalten der Variablentabelle (ID und Variablenname)

USE zenondata;
GO

CREATE OR ALTER VIEW dbo.v_kropf_messwerte AS
SELECT
    DATEADD(MILLISECOND, d.TIMESTAMP_MS,
        DATEADD(SECOND, d.TIMESTAMP_S, CAST('1970-01-01' AS datetime2(3)))) AS zeit_utc,
    v.NAME_SPALTE AS variable,
    d.VALUE       AS wert
FROM dbo.KROPF_MW AS d
JOIN dbo.KROPF_VARIABLES AS v
    ON v.ID_SPALTE = d.VARIABLE;
GO
