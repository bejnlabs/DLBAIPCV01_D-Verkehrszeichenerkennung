"""
Schneidet alle als 'verbot' (Klasse 0) annotierten Schilder aus den eigenen
Frames aus, vergroessert sie und legt sie in ergebnisse/pruefung_verbot/ ab.

Zweck: Pruefen, ob unter 'verbot' Zeichen stecken, die laut GTSDB-ReadMe zu
'sonstige' gehoeren (Klasse 6, 14, 17, 32, 41, 42: Aufhebungszeichen, Stopp,
Verbot der Einfahrt).

Aufruf (aus dem Projektverzeichnis):
    python code/pruefe_verbot.py
"""

from pathlib import Path

import cv2

BILDER = Path("daten/eigene/images")
LABELS = Path("daten/eigene/labels")
AUSGABE = Path("ergebnisse/pruefung_verbot")
KLASSE = 0          # 0 = verbot
RAND = 0.3          # 30 % Rand um die Box, damit das Umfeld sichtbar bleibt
ZIELHOEHE = 200     # Ausschnitte auf diese Hoehe vergroessern


def main():
    AUSGABE.mkdir(parents=True, exist_ok=True)
    anzahl = 0

    for label in sorted(LABELS.rglob("*.txt")):
        bilder = list(BILDER.rglob(f"{label.stem}.jpg"))
        if not bilder:
            continue
        zeilen = label.read_text(encoding="utf-8").split("\n")
        bild = None

        for nr, zeile in enumerate(zeilen):
            teile = zeile.split()
            if len(teile) != 5 or int(teile[0]) != KLASSE:
                continue
            if bild is None:
                bild = cv2.imread(str(bilder[0]))
                hoehe, breite = bild.shape[:2]
            x, y, b, h = (float(t) for t in teile[1:])
            links = max(int((x - b / 2 - b * RAND) * breite), 0)
            rechts = min(int((x + b / 2 + b * RAND) * breite), breite)
            oben = max(int((y - h / 2 - h * RAND) * hoehe), 0)
            unten = min(int((y + h / 2 + h * RAND) * hoehe), hoehe)

            ausschnitt = bild[oben:unten, links:rechts]
            faktor = ZIELHOEHE / ausschnitt.shape[0]
            ausschnitt = cv2.resize(ausschnitt, None, fx=faktor, fy=faktor,
                                    interpolation=cv2.INTER_CUBIC)
            # Dateiname nennt Bild und Zeilennummer -> Fundstelle fuer die Korrektur
            ziel = AUSGABE / f"{label.stem}_zeile{nr + 1}.jpg"
            cv2.imwrite(str(ziel), ausschnitt)
            anzahl += 1

    print(f"{anzahl} Ausschnitte in {AUSGABE} geschrieben (erwartet: 34).")


if __name__ == "__main__":
    main()
