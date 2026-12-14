"""
Brücke für die Brunnen-Zisternen-Anlage: liest die Shelly-Strommesser der Pumpen
über MQTT (z. B. HiveMQ) und stellt die Werte als OPC-UA-Server bereit. zenon liest
sie mit dem Standardtreiber OPC UA Client (OPCUA32), archiviert sie im Historian und
lagert sie in den SQL Server aus. Von dort holt sql_import.py die Daten für die Prognose.

Unterstützt:
  Shelly Gen2 und neuer (Plus, Pro, Gen3, Gen4), Komponente switch:<kanal>
    <präfix>/status/switch:<kanal>  vollständiger Status (Statusmeldungen über MQTT einschalten)
    <präfix>/events/rpc             Änderungsmeldungen (NotifyStatus)
    <präfix>/online                 true/false
    zusätzlich Abfrage per RPC Switch.GetStatus im eingestellten Intervall
  Shelly Gen1 (z. B. Shelly 1PM, Plug S), Präfix shellies/<geräte-id>
    <präfix>/relay/<kanal>/power    Leistung in W
    <präfix>/relay/<kanal>/energy   Zähler in Wattminuten (beginnt nach Neustart bei 0)
    <präfix>/relay/<kanal>          on/off
    <präfix>/online                 true/false
  Weitere MQTT-Werte aus [[messwert]], z. B. Wasserzähler oder Füllstand

Zählerstände laufen in der Brücke ohne Rücksprung weiter: Beginnt ein Zähler nach
einem Neustart wieder bei 0, rechnet die Brücke den letzten Stand dazu. Die Versätze
stehen in der Zustandsdatei (Standard: data/bridge_zustand.json).

OPC-UA-Knoten (Namensraum aus [opcua] namensraum), Bezeichner als Zeichenkette:
  Brunnen.<Pumpe>.Leistung_W, .Energie_kWh, .Laeuft, .Online, .Spannung_V, .Strom_A,
  .Temperatur_C, .Letzte_Meldung
  Brunnen.Gesamt.Leistung_W, .Energie_kWh, .Pumpen_an
  Brunnen.Messwerte.<Name>

Aufruf:
  uv run python -m project_kropf_2027.shelly_bridge
  uv run python -m project_kropf_2027.shelly_bridge --config config/bridge.toml
Das Passwort für den MQTT-Broker kommt aus der Umgebungsvariable KROPF_MQTT_PASSWORT.
"""

import argparse
import asyncio
import json
import logging
import os
import re
import sys
import tomllib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import paho.mqtt.client as mqtt
from asyncua import Server, ua

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "config" / "bridge.toml"
PASSWORT_ENV = "KROPF_MQTT_PASSWORT"
NAME_MUSTER = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")

log = logging.getLogger("shelly_bridge")


# ---- Konfiguration ---------------------------------------------------------------

@dataclass(frozen=True)
class Pumpe:
    name: str                 # z. B. Brunnenpumpe (Buchstaben, Ziffern, _)
    shelly: str               # MQTT-Präfix des Geräts, Gen1: shellies/<id>
    generation: int = 2       # 1 = Gen1, 2 = Gen2 und neuer
    kanal: int = 0


@dataclass(frozen=True)
class Messwert:
    name: str
    topic: str
    json: str = ""            # Pfad im JSON, z. B. "total" oder "params.em:0.total_act_power"; leer = Zahl
    faktor: float = 1.0
    zaehler: bool = False     # True: Rücksprünge ausgleichen (Zählerstand)


@dataclass(frozen=True)
class Einstellungen:
    host: str = "localhost"
    port: int = 1883
    tls: bool = False
    benutzer: str = ""
    client_id: str = "kropf-bridge"
    abfrage_intervall_s: float = 60.0
    endpunkt: str = "opc.tcp://127.0.0.1:4840/kropf/"
    namensraum: str = "urn:kropf:brunnen"
    zustand_datei: Path = PROJECT_ROOT / "data" / "bridge_zustand.json"
    pumpen: tuple[Pumpe, ...] = ()
    messwerte: tuple[Messwert, ...] = ()


def lade_einstellungen(pfad: Path) -> Einstellungen:
    if not pfad.exists():
        raise FileNotFoundError(
            f"Konfiguration fehlt: {pfad}\n"
            "Kopiere config/bridge.example.toml nach config/bridge.toml und trage Broker und Shellys ein."
        )
    k = tomllib.loads(pfad.read_text(encoding="utf-8-sig"))
    m, o, b = k.get("mqtt", {}), k.get("opcua", {}), k.get("bridge", {})
    pumpen = tuple(Pumpe(**p) for p in k.get("pumpe", []))
    messwerte = tuple(Messwert(**w) for w in k.get("messwert", []))
    namen = [p.name for p in pumpen] + [w.name for w in messwerte]
    for n in namen:
        if not NAME_MUSTER.match(n) or n == "Gesamt":
            raise ValueError(f"Ungültiger Name '{n}': nur Buchstaben, Ziffern und _, nicht 'Gesamt'")
    if len(set(namen)) != len(namen):
        raise ValueError("Namen von Pumpen und Messwerten müssen eindeutig sein")
    for p in pumpen:
        if p.generation not in (1, 2):
            raise ValueError(f"Pumpe {p.name}: generation muss 1 oder 2 sein")
    if not pumpen and not messwerte:
        raise ValueError("Keine [[pumpe]] und kein [[messwert]] konfiguriert")
    zustand = b.get("zustand_datei")
    return Einstellungen(
        host=m.get("host", "localhost"), port=int(m.get("port", 1883)), tls=bool(m.get("tls", False)),
        benutzer=m.get("benutzer", ""), client_id=m.get("client_id", "kropf-bridge"),
        abfrage_intervall_s=float(m.get("abfrage_intervall_s", 60)),
        endpunkt=o.get("endpunkt", "opc.tcp://127.0.0.1:4840/kropf/"),
        namensraum=o.get("namensraum", "urn:kropf:brunnen"),
        zustand_datei=(PROJECT_ROOT / zustand) if zustand else PROJECT_ROOT / "data" / "bridge_zustand.json",
        pumpen=pumpen, messwerte=messwerte,
    )


# ---- Zähler ohne Rücksprung ------------------------------------------------------------

class Zaehlerstaende:
    """Führt Zählerstände monoton weiter, auch wenn das Gerät bei 0 neu beginnt."""

    def __init__(self, datei: Path):
        self.datei = datei
        self.werte: dict[str, dict[str, float]] = {}
        self.geaendert = False
        if datei.exists():
            try:
                self.werte = json.loads(datei.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                log.warning("Zustandsdatei %s nicht lesbar (%s), beginne neu", datei, exc)

    def weiter(self, name: str, roh: float) -> float:
        z = self.werte.setdefault(name, {"versatz": 0.0, "letzter_roh": roh})
        if roh < z["letzter_roh"] - 1e-6:          # Zähler hat neu begonnen
            z["versatz"] += z["letzter_roh"]
            log.warning("%s: Zähler sprang von %.3f auf %.3f, Stand läuft weiter", name, z["letzter_roh"], roh)
            self.geaendert = True
            self.speichern()
        if roh != z["letzter_roh"]:
            z["letzter_roh"] = roh
            self.geaendert = True
        return z["versatz"] + roh

    def speichern(self) -> None:
        if not self.geaendert:
            return
        self.datei.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.datei.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.werte, indent=1), encoding="utf-8")
        tmp.replace(self.datei)
        self.geaendert = False


# ---- OPC UA --------------------------------------------------------------------------

@dataclass
class Knoten:
    var: object
    typ: ua.VariantType
    wert: object = None


@dataclass
class PumpenZustand:
    pumpe: Pumpe
    knoten: dict[str, Knoten] = field(default_factory=dict)


PUMPEN_VARIABLEN = {
    "Leistung_W": ua.VariantType.Double,
    "Energie_kWh": ua.VariantType.Double,
    "Laeuft": ua.VariantType.Boolean,
    "Online": ua.VariantType.Boolean,
    "Spannung_V": ua.VariantType.Double,
    "Strom_A": ua.VariantType.Double,
    "Temperatur_C": ua.VariantType.Double,
    "Letzte_Meldung": ua.VariantType.DateTime,
}
STARTWERT = {ua.VariantType.Double: 0.0, ua.VariantType.Boolean: False,
             ua.VariantType.Int32: 0, ua.VariantType.DateTime: datetime(1970, 1, 1, tzinfo=timezone.utc)}


class Bruecke:
    def __init__(self, e: Einstellungen):
        self.e = e
        self.zaehler = Zaehlerstaende(e.zustand_datei)
        self.server = Server()
        self.pumpen: dict[str, PumpenZustand] = {}
        self.gesamt: dict[str, Knoten] = {}
        self.messwerte: dict[str, Knoten] = {}
        self.routen: dict[str, tuple] = {}         # Topic -> (Art, Ziel)
        self.rpc_ids = {i + 1: p.name for i, p in enumerate(e.pumpen)}
        self.messwert_cfg = {w.name: w for w in e.messwerte}
        self.queue: asyncio.Queue | None = None
        self.loop: asyncio.AbstractEventLoop | None = None
        self.client: mqtt.Client | None = None

    # -- OPC-UA-Adressraum
    async def _variable(self, eltern, idx: int, bezeichner: str, name: str, typ: ua.VariantType) -> Knoten:
        var = await eltern.add_variable(ua.NodeId(bezeichner, idx), name, ua.Variant(STARTWERT[typ], typ))
        # Bis zum ersten Messwert gilt der Wert als ungültig
        await var.write_value(ua.DataValue(ua.Variant(STARTWERT[typ], typ),
                                           StatusCode=ua.StatusCode(ua.StatusCodes.BadWaitingForInitialData)))
        return Knoten(var, typ)

    async def baue_server(self) -> None:
        await self.server.init()
        self.server.set_endpoint(self.e.endpunkt)
        self.server.set_server_name("Kropf Brunnen-Bruecke")
        self.server.set_security_policy([ua.SecurityPolicyType.NoSecurity])
        idx = await self.server.register_namespace(self.e.namensraum)
        brunnen = await self.server.nodes.objects.add_folder(ua.NodeId("Brunnen", idx), "Brunnen")
        for p in self.e.pumpen:
            obj = await brunnen.add_object(ua.NodeId(f"Brunnen.{p.name}", idx), p.name)
            z = PumpenZustand(p)
            for name, typ in PUMPEN_VARIABLEN.items():
                z.knoten[name] = await self._variable(obj, idx, f"Brunnen.{p.name}.{name}", name, typ)
            self.pumpen[p.name] = z
        if self.e.pumpen:
            obj = await brunnen.add_object(ua.NodeId("Brunnen.Gesamt", idx), "Gesamt")
            for name, typ in [("Leistung_W", ua.VariantType.Double), ("Energie_kWh", ua.VariantType.Double),
                              ("Pumpen_an", ua.VariantType.Int32)]:
                self.gesamt[name] = await self._variable(obj, idx, f"Brunnen.Gesamt.{name}", name, typ)
        if self.e.messwerte:
            ordner = await brunnen.add_folder(ua.NodeId("Brunnen.Messwerte", idx), "Messwerte")
            for w in self.e.messwerte:
                self.messwerte[w.name] = await self._variable(
                    ordner, idx, f"Brunnen.Messwerte.{w.name}", w.name, ua.VariantType.Double)

    async def setze(self, k: Knoten, wert, zeit: datetime) -> None:
        if k.typ == ua.VariantType.Double:
            wert = float(wert)
        elif k.typ == ua.VariantType.Boolean:
            wert = bool(wert)
        elif k.typ == ua.VariantType.Int32:
            wert = int(wert)
        k.wert = wert
        await k.var.write_value(ua.DataValue(ua.Variant(wert, k.typ), SourceTimestamp=zeit,
                                             StatusCode=ua.StatusCode(ua.StatusCodes.Good)))

    # -- MQTT-Themen
    def baue_routen(self) -> None:
        for p in self.e.pumpen:
            s, k = p.shelly.rstrip("/"), p.kanal
            if p.generation == 2:
                self.routen[f"{s}/status/switch:{k}"] = ("g2_status", p.name)
                self.routen[f"{s}/events/rpc"] = ("g2_events", p.name)
            else:
                self.routen[f"{s}/relay/{k}/power"] = ("g1_power", p.name)
                self.routen[f"{s}/relay/{k}/energy"] = ("g1_energy", p.name)
                self.routen[f"{s}/relay/{k}"] = ("g1_relay", p.name)
            self.routen[f"{s}/online"] = ("online", p.name)
        for w in self.e.messwerte:
            self.routen[w.topic] = ("messwert", w.name)
        self.routen[f"{self.e.client_id}/rpc"] = ("rpc_antwort", None)

    # -- Verarbeitung
    async def pumpe_aktualisieren(self, name: str, status: dict, zeit: datetime) -> None:
        """Übernimmt Felder eines Gen2-Switch-Status (vollständig oder teilweise)."""
        z = self.pumpen[name]
        if "apower" in status:
            await self.setze(z.knoten["Leistung_W"], status["apower"], zeit)
        if isinstance(status.get("aenergy"), dict) and "total" in status["aenergy"]:
            stand_wh = self.zaehler.weiter(f"{name}.aenergy_wh", float(status["aenergy"]["total"]))
            await self.setze(z.knoten["Energie_kWh"], stand_wh / 1000.0, zeit)
        if "output" in status:
            await self.setze(z.knoten["Laeuft"], status["output"], zeit)
        if "voltage" in status:
            await self.setze(z.knoten["Spannung_V"], status["voltage"], zeit)
        if "current" in status:
            await self.setze(z.knoten["Strom_A"], status["current"], zeit)
        if isinstance(status.get("temperature"), dict) and status["temperature"].get("tC") is not None:
            await self.setze(z.knoten["Temperatur_C"], status["temperature"]["tC"], zeit)
        await self.lebenszeichen(name, zeit)

    async def lebenszeichen(self, name: str, zeit: datetime) -> None:
        z = self.pumpen[name]
        await self.setze(z.knoten["Letzte_Meldung"], zeit, zeit)
        if z.knoten["Online"].wert is not True:
            await self.setze(z.knoten["Online"], True, zeit)

    async def summen(self, zeit: datetime) -> None:
        if not self.gesamt:
            return
        leistung = [z.knoten["Leistung_W"].wert for z in self.pumpen.values()]
        energie = [z.knoten["Energie_kWh"].wert for z in self.pumpen.values()]
        laeuft = [z.knoten["Laeuft"].wert for z in self.pumpen.values()]
        if all(v is not None for v in leistung):
            await self.setze(self.gesamt["Leistung_W"], sum(leistung), zeit)
        if all(v is not None for v in energie):            # erst, wenn jede Pumpe einen Stand hat
            await self.setze(self.gesamt["Energie_kWh"], sum(energie), zeit)
        await self.setze(self.gesamt["Pumpen_an"], sum(1 for v in laeuft if v), zeit)

    async def verarbeite(self, topic: str, payload: bytes, zeit: datetime) -> None:
        route = self.routen.get(topic)
        if route is None:
            return
        art, ziel = route
        text = payload.decode("utf-8", errors="replace").strip()
        try:
            if art == "g2_status":
                await self.pumpe_aktualisieren(ziel, json.loads(text), zeit)
            elif art == "g2_events":
                nachricht = json.loads(text)
                teil = nachricht.get("params", {}).get(f"switch:{self.pumpen[ziel].pumpe.kanal}")
                if nachricht.get("method") in ("NotifyStatus", "NotifyFullStatus") and isinstance(teil, dict):
                    await self.pumpe_aktualisieren(ziel, teil, zeit)
            elif art == "rpc_antwort":
                nachricht = json.loads(text)
                name = self.rpc_ids.get(nachricht.get("id"))
                if name and isinstance(nachricht.get("result"), dict):
                    await self.pumpe_aktualisieren(name, nachricht["result"], zeit)
                elif name and "error" in nachricht:
                    log.warning("%s: RPC-Fehler %s", name, nachricht["error"])
            elif art == "g1_power":
                await self.setze(self.pumpen[ziel].knoten["Leistung_W"], float(text), zeit)
                await self.lebenszeichen(ziel, zeit)
            elif art == "g1_energy":                       # Wattminuten -> kWh
                stand = self.zaehler.weiter(f"{ziel}.energy_wmin", float(text))
                await self.setze(self.pumpen[ziel].knoten["Energie_kWh"], stand / 60000.0, zeit)
                await self.lebenszeichen(ziel, zeit)
            elif art == "g1_relay":
                if text in ("on", "off"):
                    await self.setze(self.pumpen[ziel].knoten["Laeuft"], text == "on", zeit)
                    await self.lebenszeichen(ziel, zeit)
            elif art == "online":
                online = text.lower() in ("true", "1", "online")
                await self.setze(self.pumpen[ziel].knoten["Online"], online, zeit)
                if not online:
                    log.warning("%s ist offline", ziel)
            elif art == "messwert":
                w = self.messwert_cfg[ziel]
                wert = json_wert(text, w.json) * w.faktor
                if w.zaehler:
                    wert = self.zaehler.weiter(f"messwert.{w.name}", wert)
                await self.setze(self.messwerte[ziel], wert, zeit)
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            log.warning("Nachricht auf %s nicht verwertbar (%s): %.200s", topic, exc, text)
            return
        if art != "messwert":
            await self.summen(zeit)

    # -- MQTT-Client (läuft in eigenem Thread, übergibt Nachrichten an asyncio)
    def starte_mqtt(self) -> None:
        c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=self.e.client_id)
        if self.e.benutzer:
            c.username_pw_set(self.e.benutzer, os.environ.get(PASSWORT_ENV))
        if self.e.tls:
            c.tls_set()
        c.reconnect_delay_set(min_delay=1, max_delay=60)

        def verbunden(client, _userdata, _flags, reason_code, _props):
            if reason_code.is_failure:
                log.error("MQTT-Verbindung abgelehnt: %s", reason_code)
                return
            log.info("Mit MQTT-Broker %s:%s verbunden", self.e.host, self.e.port)
            client.subscribe([(t, 1) for t in self.routen])
            self.loop.call_soon_threadsafe(self.queue.put_nowait, ("__abfrage__", b"", None))

        def getrennt(_client, _userdata, _flags, reason_code, _props):
            log.warning("MQTT-Verbindung getrennt (%s), neuer Versuch folgt", reason_code)

        def nachricht(_client, _userdata, msg):
            zeit = datetime.now(timezone.utc)
            self.loop.call_soon_threadsafe(self.queue.put_nowait, (msg.topic, msg.payload, zeit))

        c.on_connect, c.on_disconnect, c.on_message = verbunden, getrennt, nachricht
        c.connect_async(self.e.host, self.e.port, keepalive=60)
        c.loop_start()
        self.client = c

    def status_abfragen(self) -> None:
        """Fragt alle Gen2-Pumpen per RPC Switch.GetStatus ab (Antwort auf <client_id>/rpc)."""
        if self.client is None or not self.client.is_connected():
            return
        for rpc_id, name in self.rpc_ids.items():
            p = self.pumpen[name].pumpe
            if p.generation == 2:
                anfrage = {"id": rpc_id, "src": self.e.client_id, "method": "Switch.GetStatus",
                           "params": {"id": p.kanal}}
                self.client.publish(f"{p.shelly.rstrip('/')}/rpc", json.dumps(anfrage), qos=1)

    async def abfrage_schleife(self) -> None:
        while True:
            await asyncio.sleep(self.e.abfrage_intervall_s)
            self.status_abfragen()

    async def speicher_schleife(self) -> None:
        while True:
            await asyncio.sleep(30)
            self.zaehler.speichern()

    async def laufen(self) -> None:
        self.loop = asyncio.get_running_loop()
        self.queue = asyncio.Queue()
        await self.baue_server()
        self.baue_routen()
        aufgaben = []
        async with self.server:
            log.info("OPC-UA-Server läuft: %s (Namensraum %s)", self.e.endpunkt, self.e.namensraum)
            self.starte_mqtt()
            aufgaben.append(asyncio.create_task(self.speicher_schleife()))
            if self.e.abfrage_intervall_s > 0:
                aufgaben.append(asyncio.create_task(self.abfrage_schleife()))
            try:
                while True:
                    topic, payload, zeit = await self.queue.get()
                    if topic == "__abfrage__":
                        self.status_abfragen()
                    else:
                        await self.verarbeite(topic, payload, zeit)
            finally:
                for a in aufgaben:
                    a.cancel()
                if self.client is not None:
                    self.client.loop_stop()
                    self.client.disconnect()
                self.zaehler.speichern()
                log.info("Brücke beendet, Zählerstände gespeichert")


def json_wert(text: str, pfad: str) -> float:
    """Liest eine Zahl aus einer MQTT-Nachricht; pfad trennt JSON-Schlüssel mit Punkten."""
    if not pfad:
        return float(text)
    wert = json.loads(text)
    for teil in pfad.split("."):
        if isinstance(wert, list):
            wert = wert[int(teil)]
        else:
            wert = wert[teil]
    return float(wert)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Shelly-Strommesser (MQTT) als OPC-UA-Server für zenon")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH, help="Pfad zur bridge.toml")
    parser.add_argument("--debug", action="store_true", help="ausführliche Ausgabe")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.debug else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    if not args.debug:
        logging.getLogger("asyncua").setLevel(logging.ERROR)    # Hinweise zu fehlender Verschlüsselung ausblenden
    try:
        einstellungen = lade_einstellungen(args.config)
    except (FileNotFoundError, ValueError, TypeError) as exc:
        print(f"FEHLER: {exc}")
        return 1
    try:
        asyncio.run(Bruecke(einstellungen).laufen())
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
