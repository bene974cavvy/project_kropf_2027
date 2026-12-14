-- Legt die Datenbank an, in die zenon die Archivdaten auslagert.
-- Ausführen in SQL Server Management Studio (SSMS), angemeldet als Administrator der Instanz.
-- Gibt es die Datenbank auf dem Server schon, ändert das Skript nichts.

IF DB_ID(N'zenondata') IS NULL
    CREATE DATABASE zenondata;
GO

-- Optional: eigener Lese-Login für die Prognose.
-- Nur nötig, wenn Python nicht mit Windows-Anmeldung arbeitet. Setzt voraus, dass in den
-- Servereigenschaften unter Sicherheit "SQL Server- und Windows-Authentifizierung" aktiv ist.
-- Passwort ersetzen und danach in der Umgebungsvariable KROPF_DB_PASSWORT hinterlegen.
--
-- CREATE LOGIN prognose_leser WITH PASSWORD = N'<sicheres Passwort>';
-- GO
-- USE zenondata;
-- CREATE USER prognose_leser FOR LOGIN prognose_leser;
-- ALTER ROLE db_datareader ADD MEMBER prognose_leser;
-- GO
