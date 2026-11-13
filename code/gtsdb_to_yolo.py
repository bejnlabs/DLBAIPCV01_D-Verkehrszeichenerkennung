"""
Konvertiert den German Traffic Sign Detection Benchmark (GTSDB) in das
von Ultralytics YOLO erwartete Datensatzformat.

Was das Skript tut:
  1. liest die Annotationsdatei gt.txt ein
  2. wandelt die PPM-Bilder nach JPG um
  3. rechnet die Eckkoordinaten (links, oben, rechts, unten) in das
     YOLO-Format um (Klasse, x_mitte, y_mitte, breite, hoehe; normiert)
  4. fasst die 43 Feinklassen zu 4 Grobkategorien zusammen
  5. teilt die Bilder reproduzierbar in train / val / test
  6. schreibt eine data.yaml

Aufruf:
    python gtsdb_to_yolo.py

WICHTIG vor dem ersten Lauf:
    Pruefe mit `head -5 gt.txt`, ob das Format deiner Annotationsdatei
    tatsaechlich  Dateiname;links;oben;rechts;unten;KlassenID  ist.
    Weicht es ab, muss die Funktion lies_annotationen() angepasst werden.
"""

import random
import shutil
from collections import defaultdict
from pathlib import Path

from PIL import Image

# ----------------------------------------------------------------------
# Einstellungen -- hier ggf. anpassen
# ----------------------------------------------------------------------
ROH = Path("daten/roh/FullIJCNN2013")  # enthaelt gt.txt und die .ppm-Dateien
ZIEL = Path("daten/yolo")  # wird neu angelegt
ANTEIL_TRAIN, ANTEIL_VAL = 0.70, 0.15  # Rest = test
ZUFALLSSAAT = 42  # feste Saat -> reproduzierbarer Split
LEERE_BILDER_UEBERNEHMEN = True  # Bilder ohne Schild als Negativbeispiele

# Zusammenfassung der 43 GTSDB-Feinklassen auf 4 Grobkategorien.
# Diese Einteilung ist in der Literatur zu GTSDB gebraeuchlich, sollte
# aber gegen die Datensatzbeschreibung geprueft werden.
GROBKLASSEN = {
    "verbot": [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 15, 16],
    "gefahr": [11, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31],
    "gebot": [33, 34, 35, 36, 37, 38, 39, 40],
    "sonstige": [6, 12, 13, 14, 17, 32, 41, 42],
}
NAMEN = list(GROBKLASSEN.keys())
FEIN_ZU_GROB = {f: i for i, name in enumerate(NAMEN) for f in GROBKLASSEN[name]}


def lies_annotationen(pfad: Path) -> dict:
    """Liefert {dateiname: [(links, oben, rechts, unten, klassen_id), ...]}."""
    boxen = defaultdict(list)
    with open(pfad, encoding="utf-8") as f:
        for zeile in f:
            zeile = zeile.strip()
            if not zeile:
                continue
            teile = zeile.split(";")
            if len(teile) < 6:
                print(f"  uebersprungen (unerwartetes Format): {zeile}")
                continue
            name = teile[0]
            links, oben, rechts, unten = (int(float(t)) for t in teile[1:5])
            klasse = int(teile[5])
            boxen[name].append((links, oben, rechts, unten, klasse))
    return boxen


def nach_yolo(links, oben, rechts, unten, breite, hoehe):
    """Eckkoordinaten -> normierte Mittelpunktdarstellung."""
    x_mitte = ((links + rechts) / 2) / breite
    y_mitte = ((oben + unten) / 2) / hoehe
    b = (rechts - links) / breite
    h = (unten - oben) / hoehe
    return x_mitte, y_mitte, b, h


def main():
    global ROH
    if not (ROH / "gt.txt").exists():
        treffer = list(ROH.rglob("gt.txt")) if ROH.exists() else []
        if not treffer:
            raise SystemExit(f"Keine gt.txt unterhalb von {ROH} gefunden.")
        ROH = treffer[0].parent
        print(f"Datenverzeichnis erkannt: {ROH}")
    gt = ROH / "gt.txt"

    boxen = lies_annotationen(gt)
    bilder = sorted(p for p in ROH.glob("*.ppm"))
    if not bilder:
        raise SystemExit(f"Keine .ppm-Dateien in {ROH} gefunden.")

    if not LEERE_BILDER_UEBERNEHMEN:
        bilder = [p for p in bilder if p.name in boxen]

    random.Random(ZUFALLSSAAT).shuffle(bilder)
    n = len(bilder)
    g1 = int(n * ANTEIL_TRAIN)
    g2 = int(n * (ANTEIL_TRAIN + ANTEIL_VAL))
    aufteilung = {"train": bilder[:g1], "val": bilder[g1:g2], "test": bilder[g2:]}

    if ZIEL.exists():
        shutil.rmtree(ZIEL)
    for teil in aufteilung:
        (ZIEL / "images" / teil).mkdir(parents=True, exist_ok=True)
        (ZIEL / "labels" / teil).mkdir(parents=True, exist_ok=True)

    statistik = defaultdict(int)
    for teil, dateien in aufteilung.items():
        for pfad in dateien:
            with Image.open(pfad) as bild:
                breite, hoehe = bild.size
                bild.convert("RGB").save(
                    ZIEL / "images" / teil / f"{pfad.stem}.jpg", quality=95
                )

            zeilen = []
            for links, oben, rechts, unten, feinklasse in boxen.get(pfad.name, []):
                if feinklasse not in FEIN_ZU_GROB:
                    print(f"  unbekannte Klassen-ID {feinklasse} in {pfad.name}")
                    continue
                grob = FEIN_ZU_GROB[feinklasse]
                x, y, b, h = nach_yolo(links, oben, rechts, unten, breite, hoehe)
                if not (0 < b <= 1 and 0 < h <= 1):
                    print(f"  ungueltige Box in {pfad.name} -- uebersprungen")
                    continue
                zeilen.append(f"{grob} {x:.6f} {y:.6f} {b:.6f} {h:.6f}")
                statistik[NAMEN[grob]] += 1

            (ZIEL / "labels" / teil / f"{pfad.stem}.txt").write_text(
                "\n".join(zeilen), encoding="utf-8"
            )

    (ZIEL / "data.yaml").write_text(
        "path: " + str(ZIEL.resolve()).replace("\\", "/") + "\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        f"nc: {len(NAMEN)}\n"
        f"names: {NAMEN}\n",
        encoding="utf-8",
    )

    print("\nFertig.")
    for teil, dateien in aufteilung.items():
        print(f"  {teil:5s}: {len(dateien)} Bilder")
    print("\nObjekte je Grobklasse (fuer den Bericht -- Klassenverteilung):")
    for name in NAMEN:
        print(f"  {name:9s}: {statistik[name]}")


if __name__ == "__main__":
    main()
