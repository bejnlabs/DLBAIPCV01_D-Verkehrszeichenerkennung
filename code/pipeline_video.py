"""
Verarbeitungspipeline fuer Dashcam-Aufnahmen (simulierte Echtzeitumgebung).

Das Video wird Bild fuer Bild verarbeitet. Es werden keine Frames verworfen
und kein 30-fps-Takt eingehalten; die Echtzeitfaehigkeit wird an der
gemessenen Verarbeitungszeit je Frame beurteilt (Budget 1000 / 30 = 33,3 ms).

Ablauf je Frame:
    1. Dekodierung des Videoframes
    2. Skalierung von 3840x2160 auf 1360x800 (Aufloesung der GTSDB-Bilder)
    3. Inferenz mit dem trainierten YOLO-Modell
    4. Einzeichnen der Detektionen
    5. Schreiben in das Ausgabevideo

Die Schritte 1 bis 4 werden getrennt gemessen, damit sich die Rechenzeit
den einzelnen Schritten zuordnen laesst und nicht pauschal dem Modell
zugerechnet wird. Schritt 5 wird nicht einzeln gemessen.

Interpolationsverfahren: INTER_LINEAR statt INTER_AREA. Vergleich vom
12.11.2026 ueber alle 4.921 Frames: Skalierung 25,9 ms -> 2,4 ms,
Durchsatz 16,9 -> 33,2 fps, Detektionen 5.665 -> 5.669. Die Genauigkeit
gegen Labels wurde nur mit INTER_AREA gemessen (siehe Projektdokumentation).

Aufruf (aus dem Projektverzeichnis):
    python code/pipeline_video.py
"""

import csv
import time
from collections import Counter
from pathlib import Path

import cv2
from ultralytics import YOLO

# ----------------------------------------------------------------------
# Einstellungen
# ----------------------------------------------------------------------
MODELL = Path("runs/detect/baseline/weights/best.pt")
VIDEO = Path("daten/video/clipA.mov")
AUSGABE_VIDEO = Path("ergebnisse/clipA_detektiert.mp4")
AUSGABE_ZEITEN = Path("ergebnisse/laufzeiten_clipA.csv")

ZIEL_BREITE, ZIEL_HOEHE = 1360, 800  # Aufloesung der GTSDB-Bilder
INTERPOLATION = cv2.INTER_LINEAR  # schneller als INTER_AREA, siehe oben
IMGSZ = 960  # muss der Trainingskonfiguration entsprechen
CONF = 0.25  # Konfidenzschwelle
MAX_FRAMES = None  # None = ganzes Video, sonst z. B. 300 zum Testen


def kennzahlen(werte):
    """Mittelwert, Median und 95. Perzentil einer Messreihe in Millisekunden."""
    if not werte:
        return 0.0, 0.0, 0.0
    sortiert = sorted(werte)
    n = len(sortiert)
    mittel = sum(sortiert) / n
    median = sortiert[n // 2]
    p95 = sortiert[min(int(n * 0.95), n - 1)]
    return mittel * 1000, median * 1000, p95 * 1000


def main():
    if not MODELL.exists():
        raise SystemExit(f"Modell nicht gefunden: {MODELL}")
    if not VIDEO.exists():
        raise SystemExit(f"Video nicht gefunden: {VIDEO}")

    AUSGABE_VIDEO.parent.mkdir(parents=True, exist_ok=True)

    modell = YOLO(str(MODELL))
    namen = modell.names

    quelle = cv2.VideoCapture(str(VIDEO))
    if not quelle.isOpened():
        raise SystemExit(f"Video konnte nicht geoeffnet werden: {VIDEO}")

    fps = quelle.get(cv2.CAP_PROP_FPS) or 30.0
    gesamt = int(quelle.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Quelle: {VIDEO.name}, {gesamt} Frames, {fps:.2f} fps")

    ziel = cv2.VideoWriter(
        str(AUSGABE_VIDEO),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (ZIEL_BREITE, ZIEL_HOEHE),
    )

    # Aufwaermlauf: der erste Inferenzaufruf umfasst CUDA-Initialisierung und
    # Kernel-Optimierung und dauert ein Vielfaches der spaeteren Aufrufe. Er
    # wird vor der Messung durchgefuehrt und nicht protokolliert.
    gelesen, erster = quelle.read()
    if gelesen:
        modell.predict(
            cv2.resize(erster, (ZIEL_BREITE, ZIEL_HOEHE), interpolation=INTERPOLATION),
            imgsz=IMGSZ,
            conf=CONF,
            verbose=False,
        )
    quelle.set(cv2.CAP_PROP_POS_FRAMES, 0)
    print("Aufwaermlauf abgeschlossen, Messung beginnt")

    t_dekod, t_vorver, t_infer, t_zeichnen = [], [], [], []
    anzahl_objekte = []
    detektionen = Counter()
    konfidenzen = []
    nummer = 0

    t_start = time.perf_counter()
    while True:
        if MAX_FRAMES is not None and nummer >= MAX_FRAMES:
            break

        t0 = time.perf_counter()
        gelesen, frame = quelle.read()
        t1 = time.perf_counter()
        if not gelesen:
            break

        klein = cv2.resize(
            frame, (ZIEL_BREITE, ZIEL_HOEHE), interpolation=INTERPOLATION
        )
        t2 = time.perf_counter()

        ergebnis = modell.predict(klein, imgsz=IMGSZ, conf=CONF, verbose=False)[0]
        t3 = time.perf_counter()

        annotiert = ergebnis.plot()
        t4 = time.perf_counter()

        ziel.write(annotiert)

        t_dekod.append(t1 - t0)
        t_vorver.append(t2 - t1)
        t_infer.append(t3 - t2)
        t_zeichnen.append(t4 - t3)

        anzahl_objekte.append(len(ergebnis.boxes))
        for box in ergebnis.boxes:
            detektionen[namen[int(box.cls)]] += 1
            konfidenzen.append(float(box.conf))

        nummer += 1
        if nummer % 100 == 0:
            print(f"  {nummer} Frames verarbeitet")

    dauer = time.perf_counter() - t_start
    quelle.release()
    ziel.release()

    # ------------------------------------------------------------------
    # Auswertung
    # ------------------------------------------------------------------
    messreihen = {
        "Dekodierung": t_dekod,
        "Vorverarbeitung": t_vorver,
        "Inferenz": t_infer,
        "Einzeichnen": t_zeichnen,
    }

    print(
        f"\n{nummer} Frames in {dauer:.1f} s verarbeitet "
        f"({nummer / dauer:.1f} fps Gesamtdurchsatz)\n"
    )
    print(f"{'Schritt':<18}{'Mittel':>10}{'Median':>10}{'95 %':>10}   (ms je Frame)")
    summe_mittel = 0.0
    for bezeichnung, werte in messreihen.items():
        mittel, median, p95 = kennzahlen(werte)
        summe_mittel += mittel
        print(f"{bezeichnung:<18}{mittel:>10.2f}{median:>10.2f}{p95:>10.2f}")
    print(f"{'Summe':<18}{summe_mittel:>10.2f}")
    print(f"\nrechnerisch moegliche Bildrate: {1000 / summe_mittel:.1f} fps")

    if konfidenzen:
        print(
            f"\nDetektionen gesamt: {sum(detektionen.values())} "
            f"(mittlere Konfidenz {sum(konfidenzen) / len(konfidenzen):.3f})"
        )
        for name, anzahl in detektionen.most_common():
            print(f"  {name:<10}{anzahl:>6}")
    else:
        print("\nKeine Detektionen -- Konfidenzschwelle oder Skalierung pruefen.")

    with open(AUSGABE_ZEITEN, "w", newline="", encoding="utf-8") as f:
        schreiber = csv.writer(f, delimiter=";")
        schreiber.writerow(
            [
                "frame",
                "dekodierung_ms",
                "vorverarbeitung_ms",
                "inferenz_ms",
                "einzeichnen_ms",
                "detektionen",
            ]
        )
        for i in range(nummer):
            schreiber.writerow(
                [
                    i,
                    f"{t_dekod[i] * 1000:.3f}",
                    f"{t_vorver[i] * 1000:.3f}",
                    f"{t_infer[i] * 1000:.3f}",
                    f"{t_zeichnen[i] * 1000:.3f}",
                    anzahl_objekte[i],
                ]
            )

    print(f"\nVideo:     {AUSGABE_VIDEO}")
    print(f"Messwerte: {AUSGABE_ZEITEN}")


if __name__ == "__main__":
    main()
