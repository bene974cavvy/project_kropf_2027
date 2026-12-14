-- Rechte für den SQL-Login, mit dem zenon auslagert und Python liest.
-- Ausführen in SQL Server Management Studio (SSMS) als Administrator der Instanz
-- oder als db_owner von zenondata. Heißt der Login anders als ptk, den Namen ersetzen.
--
-- zenon legt beim Einrichten des Archivs die Tabellen an (db_ddladmin) und schreibt
-- beim Auslagern hinein (db_datawriter); sql_import.py liest sie (db_datareader).

USE zenondata;
GO

IF USER_ID(N'ptk') IS NULL
    CREATE USER ptk FOR LOGIN ptk;
GO

ALTER ROLE db_ddladmin ADD MEMBER ptk;
ALTER ROLE db_datawriter ADD MEMBER ptk;
ALTER ROLE db_datareader ADD MEMBER ptk;
GO
