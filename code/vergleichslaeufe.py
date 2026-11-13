"""
Vergleichslaeufe zur ersten Forschungsfrage.

Trainiert mehrere Konfigurationen aus Modellgroesse und Eingabeaufloesung,
wertet jede auf dem unabhaengigen Testsplit aus und schreibt alle Kennzahlen
in eine CSV-Datei. Aus dieser Datei entsteht die Ergebnistabelle des Berichts.

Aufruf (aus dem Projektverzeichnis):
    python code/vergleichslaeufe.py

Laufzeit: etwa 25 Minuten je Konfiguration auf einer RTX 4070 Ti Super.
Schliesse vorher Browser und andere Programme, die VRAM belegen.
"""

import csv
import time
import traceback
from pathlib import Path

from ultralytics import YOLO

DATEN = "daten/yolo/data.yaml"
AUSGABE = Path("ergebnisse/vergleichslaeufe.csv")
EPOCHEN = 150
BATCH = 8

# Jede Zeile ist eine Konfiguration. Die Baseline ist bewusst enthalten,
# damit alle Werte unter identischen Bedingungen entstehen.
KONFIGURATIONEN = [
    {"name": "s_960",  "modell": "yolo11s.pt", "imgsz": 960},
    {"name": "n_960",  "modell": "yolo11n.pt", "imgsz": 960},
    {"name": "s_640",  "modell": "yolo11s.pt", "imgsz": 640},
    {"name": "s_1280", "modell": "yolo11s.pt", "imgsz": 1280},
    {"name": "m_960",  "modell": "yolo11m.pt", "imgsz": 960},
]

SPALTEN = [
    "name", "modell", "imgsz", "epochen", "batch", "trainingsdauer_min",
    "precision", "recall", "mAP50", "mAP50_95",
    "vorverarbeitung_ms", "inferenz_ms", "nachverarbeitung_ms",
]


def ein_lauf(konf):
    """Trainiert eine Konfiguration und wertet sie auf dem Testsplit aus."""
    print(f"\n{'=' * 60}\n{konf['name']}: {konf['modell']} bei imgsz={konf['imgsz']}\n{'=' * 60}")

    t0 = time.perf_counter()
    modell = YOLO(konf["modell"])
    training = modell.train(
        data=DATEN,
        epochs=EPOCHEN,
        imgsz=konf["imgsz"],
        batch=BATCH,
        workers=4,
        cache=True,
        device=0,
        name=konf["name"],
        exist_ok=True,
        verbose=False,
    )
    dauer_min = (time.perf_counter() - t0) / 60

    best = Path(training.save_dir) / "weights" / "best.pt"
    bewertung = YOLO(str(best)).val(
        data=DATEN,
        split="test",
        imgsz=konf["imgsz"],
        name=f"{konf['name']}_test",
        exist_ok=True,
        verbose=False,
    )

    return {
        "name": konf["name"],
        "modell": konf["modell"],
        "imgsz": konf["imgsz"],
        "epochen": EPOCHEN,
        "batch": BATCH,
        "trainingsdauer_min": f"{dauer_min:.1f}",
        "precision": f"{bewertung.box.mp:.4f}",
        "recall": f"{bewertung.box.mr:.4f}",
        "mAP50": f"{bewertung.box.map50:.4f}",
        "mAP50_95": f"{bewertung.box.map:.4f}",
        "vorverarbeitung_ms": f"{bewertung.speed.get('preprocess', 0):.2f}",
        "inferenz_ms": f"{bewertung.speed.get('inference', 0):.2f}",
        "nachverarbeitung_ms": f"{bewertung.speed.get('postprocess', 0):.2f}",
    }


def main():
    AUSGABE.parent.mkdir(parents=True, exist_ok=True)
    zeilen = []

    for konf in KONFIGURATIONEN:
        try:
            zeilen.append(ein_lauf(konf))
        except Exception:
            # Ein fehlgeschlagener Lauf (z. B. zu wenig VRAM) darf die
            # uebrigen nicht blockieren. Der Fehler wird protokolliert.
            print(f"\nFEHLER bei {konf['name']} -- Lauf wird uebersprungen:")
            traceback.print_exc()
            continue

        # nach jedem Lauf schreiben, damit bei Abbruch nichts verloren geht
        with open(AUSGABE, "w", newline="", encoding="utf-8") as f:
            schreiber = csv.DictWriter(f, fieldnames=SPALTEN, delimiter=";")
            schreiber.writeheader()
            schreiber.writerows(zeilen)

    if not zeilen:
        raise SystemExit("Kein Lauf erfolgreich abgeschlossen.")

    print(f"\n\n{'Name':<8}{'mAP50':>9}{'mAP50-95':>11}{'Inferenz':>11}{'Training':>11}")
    for z in zeilen:
        print(f"{z['name']:<8}{z['mAP50']:>9}{z['mAP50_95']:>11}"
              f"{z['inferenz_ms'] + ' ms':>11}{z['trainingsdauer_min'] + ' min':>11}")
    print(f"\nErgebnisse: {AUSGABE}")


if __name__ == "__main__":
    main()
