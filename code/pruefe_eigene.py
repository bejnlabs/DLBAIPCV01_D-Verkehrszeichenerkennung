"""
Sichtpruefung der Konvertierung nach YOLO-Format.

Zeichnet die konvertierten Bounding Boxen in einige Trainingsbilder ein und
legt das Ergebnis in ergebnisse/pruefung_eigene/ ab. Sitzen die Rahmen auf den
Verkehrszeichen, ist die Koordinatenumrechnung korrekt.

Aufruf:
    python code/pruefe_konvertierung.py
"""

import random
from pathlib import Path

import cv2

YOLO = Path("daten/eigene")
TEIL = "val"
AUSGABE = Path("ergebnisse/pruefung_eigene")
ANZAHL = 48
SAAT = 42

# Reihenfolge muss der Liste NAMEN in gtsdb_to_yolo.py entsprechen.
NAMEN = ["verbot", "gefahr", "gebot", "sonstige"]
FARBEN = [(0, 0, 255), (0, 165, 255), (255, 128, 0), (128, 128, 128)]  # BGR


def main():
    bildordner = YOLO / "images" / TEIL
    labelordner = YOLO / "labels" / TEIL
    if not bildordner.exists():
        raise SystemExit(f"Nicht gefunden: {bildordner}")

    AUSGABE.mkdir(parents=True, exist_ok=True)

    # nur Bilder auswaehlen, die mindestens ein Objekt enthalten
    mit_objekt = [
        p
        for p in sorted(bildordner.glob("*.jpg"))
        if (labelordner / f"{p.stem}.txt").read_text(encoding="utf-8").strip()
    ]
    if not mit_objekt:
        raise SystemExit(
            "Keine Labeldatei mit Inhalt gefunden -- Konvertierung pruefen."
        )

    auswahl = random.Random(SAAT).sample(mit_objekt, min(ANZAHL, len(mit_objekt)))

    for pfad in auswahl:
        bild = cv2.imread(str(pfad))
        hoehe, breite = bild.shape[:2]
        zeilen = (
            (labelordner / f"{pfad.stem}.txt").read_text(encoding="utf-8").splitlines()
        )

        for zeile in zeilen:
            klasse, x, y, b, h = zeile.split()
            klasse = int(klasse)
            x, y, b, h = float(x), float(y), float(b), float(h)

            # normierte Mittelpunktdarstellung zurueck in Pixel-Ecken
            links = int((x - b / 2) * breite)
            oben = int((y - h / 2) * hoehe)
            rechts = int((x + b / 2) * breite)
            unten = int((y + h / 2) * hoehe)

            farbe = FARBEN[klasse % len(FARBEN)]
            cv2.rectangle(bild, (links, oben), (rechts, unten), farbe, 2)
            cv2.putText(
                bild,
                NAMEN[klasse],
                (links, max(oben - 6, 12)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                farbe,
                2,
            )

        ziel = AUSGABE / f"pruefung_{pfad.stem}.jpg"
        cv2.imwrite(str(ziel), bild)
        print(f"{ziel}  ({len(zeilen)} Objekte)")

    print(f"\n{len(auswahl)} Bilder geschrieben. Rahmen visuell kontrollieren.")


if __name__ == "__main__":
    main()
