-- Wird von src/project_kropf_2027/sql_import.py ausgeführt und muss die Spalten
-- zeit_utc, variable und wert liefern.
-- Quelle: die Tabellen, die zenon für das Archiv BR des Projekts ABSCHLUSSARBEIT_KROPF_032027
-- beim Auslagern füllt. TIMESTAMP_S und TIMESTAMP_MS sind UNIX-Zeit in UTC.
-- Werte mit gesetztem INVALID-Statusbit (Bit 18, Wert 262144) bleiben draußen. zenon setzt es,
-- wenn die Verbindung zur Quelle fehlt, zum Beispiel wenn die Shelly-Brücke nicht läuft.
-- Ein neues Archiv: Tabellennamen unten anpassen, `uv run python -m project_kropf_2027.db tabellen`
-- zeigt sie an. Die Platzhalter start, ende und namen setzt das Python-Skript ein.
SELECT zeit_utc, variable, wert
FROM (
    SELECT
        DATEADD(MILLISECOND, d.TIMESTAMP_MS,
            DATEADD(SECOND, CAST(d.TIMESTAMP_S % 86400 AS int),
                DATEADD(DAY, CAST(d.TIMESTAMP_S / 86400 AS int),
                    CAST('1970-01-01' AS datetime2(3))))) AS zeit_utc,
        v.NAME  AS variable,
        d.VALUE AS wert
    FROM dbo.ABSCHLUSSARBEIT_KROPF_032027_BR AS d
    JOIN dbo.ABSCHLUSSARBEIT_KROPF_032027_VARIABLES AS v
        ON v.VARIABLE = d.VARIABLE
    WHERE (d.STATUS & 262144) = 0
) AS m
WHERE zeit_utc >= :start
  AND zeit_utc < :ende
  AND variable IN :namen
ORDER BY zeit_utc
