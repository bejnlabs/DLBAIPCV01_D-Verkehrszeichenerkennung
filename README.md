# Echtzeit-Verkehrszeichenerkennung mit YOLO11

![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.11-EE4C2C?logo=pytorch&logoColor=white)
![Ultralytics](https://img.shields.io/badge/Ultralytics-8.4.135-111F68)
![OpenCV](https://img.shields.io/badge/OpenCV-5.0-5C3EE8?logo=opencv&logoColor=white)

Ein YOLO11-Modell erkennt Verkehrszeichen in Dashcam-Videos und ordnet sie
einer von vier Kategorien zu: **Verbot, Gefahr, Gebot, Sonstige**. Trainiert
wurde auf dem German Traffic Sign Detection Benchmark (GTSDB), getestet
zusätzlich auf eigenen 4K-Aufnahmen bei Tag, Dämmerung, Nacht und Regen.

Studienprojekt im Kurs DLBAIPCV01_D der IU Internationalen Hochschule,
Bachelor Angewandte Künstliche Intelligenz.

> **Demo-Video:** [Link folgt]

---

## Ergebnisse auf einen Blick

| | Benchmark (GTSDB-Testsplit) | Eigene Dashcam-Aufnahmen |
|---|---|---|
| mAP@0.5 | **0,981** | 0,584 |
| mAP@0.5:0.95 | **0,866** | 0,156 |
| erkannte Schilder (Konfidenz ≥ 0,25) | 192 von 196 (98,0 %) | 44 von 70 (62,9 %) |

| Pipeline über 4921 Bilder (RTX 4070 Ti Super) | Durchsatz |
|---|---|
| Skalierung mit `INTER_AREA` (Ausgangszustand) | 16,9 fps |
| Skalierung mit `INTER_LINEAR` (aktuell) | **33,2 fps** |

**Die wichtigsten Befunde:**

- **Deutlicher Domänenunterschied.** Auf eigenem Material fällt mAP@0.5
  um rund 40 %. Schon bei trockenem Tageslicht sinkt die Erkennungsquote
  von 98 % (Benchmark) auf 78 %, nachts auf 36 %.
- **Keine Verwechslungen auf eigenem Material.** Bei allen 44 erkannten
  Schildern stimmt die Kategorie. Die Fehler sind übersehene Schilder oder
  Fehlalarme; das Problem liegt in der Detektion, nicht in der Klassifikation.
- **Nachts besonders schwach:** 4 von 11 Schildern erkannt, keines der fünf
  Verbotszeichen.
- **Der Engpass war nicht das Netz.** Die Verkleinerung der 4K-Bilder
  brauchte mehr Zeit als die Inferenz. Ein anderes Interpolationsverfahren
  verdoppelt den Durchsatz und macht die Pipeline im Mittel echtzeitfähig;
  seitdem ist die Inferenz der größte Posten.
- **Die Konfidenzschwelle ist kein Hebel.** Zwischen 0,15 und 0,5 werden pro
  Schritt etwa zwei Treffer gegen zwei Fehlalarme getauscht.
- **Gezielte Augmentierung hilft kaum.** Stärkere Helligkeits-, Sättigungs-
  und Größenvariation (Auswahl auf der GTSDB-Validierung) verschiebt die
  Fehler auf eigenem Material, verringert sie aber nicht messbar.

Ausführliche Methodik, Einschränkungen und Diskussion stehen im
Projektbericht.

---

## Ablauf der Pipeline

```mermaid
flowchart LR
    A[Dashcam-Video<br/>3840 × 2160, 30 fps] --> B[Dekodierung]
    B --> C[Skalierung auf 1360 × 800<br/>INTER_LINEAR]
    C --> D[YOLO11s<br/>imgsz 960]
    D --> E[Einzeichnen<br/>Konfidenz ≥ 0,25]
    E --> F[Ausgabevideo]
```

Jeder Schritt wird einzeln gemessen. Ein Aufwärmlauf vor der Messung hält
die CUDA-Initialisierung aus den Zeiten heraus. Ausgegeben werden Mittelwert,
Median und 95. Perzentil je Schritt.

---

## Kategorien

Die Einteilung stammt aus der ReadMe des GTSDB, nicht aus einer eigenen
Festlegung.

| Kategorie | GTSDB | Typische Zeichen |
|---|---|---|
| `verbot` | prohibitory | Geschwindigkeitsbegrenzungen, Überholverbote |
| `gefahr` | danger | Gefahrzeichen (rotes Dreieck, Spitze oben) |
| `gebot` | mandatory | blaue runde Pfeilzeichen |
| `sonstige` | other | Vorfahrt gewähren, Vorfahrtstraße, Stopp, Verbot der Einfahrt, Aufhebungszeichen |

Die Kategorie `sonstige` folgt nicht der Form: „Vorfahrt gewähren“ ist ein
rotes Dreieck und gehört trotzdem hierher.

---

## Projektstruktur

```
.
├── bericht/
│   └── annotationsrichtlinie.md   Regeln für die manuelle Annotation
├── code/
│   ├── gtsdb_to_yolo.py           GTSDB ins YOLO-Format konvertieren, Split 70/15/15
│   ├── pruefe_konvertierung.py    Boxen zur Sichtprüfung einzeichnen (GTSDB)
│   ├── pruefe_eigene.py           dasselbe für die eigenen Bilder
│   ├── pruefe_verbot.py           Ausschnitte aller verbot-Boxen zur Kontrolle
│   ├── vergleichslaeufe.py        fünf Konfigurationen trainieren und vergleichen
│   ├── pipeline_video.py          Verarbeitungspipeline mit Zeitmessung
│   └── erstelle_abbildungen.py    Abb. 1 und Abb. 3 des Projektberichts
├── ergebnisse/
│   ├── abbildungen/               Abbildungen und Fehlalarmbilder
│   ├── pruefung_eigene/           Prüfbilder der eigenen Annotation
│   ├── pruefung_verbot/           Ausschnitte der verbot-Boxen
│   ├── vergleichslaeufe.csv       Kennzahlen der fünf Konfigurationen
│   └── laufzeiten_clipA_*.csv     Laufzeit je Bild (area = Ausgangszustand, linear = aktuell)
├── daten/                         nicht im Repository, siehe unten
├── runs/                          nicht im Repository (Trainingsläufe)
└── umgebung.txt                   Paketversionen (pip freeze) und GPU-Angaben
```

---

## Installation

Getestet unter Windows mit PowerShell und einer NVIDIA-GPU.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install ultralytics==8.4.135 opencv-python labelme
```

PyTorch zuerst über den CUDA-Index installieren. Sonst zieht Ultralytics die
CPU-Variante aus PyPI, und `torch.cuda.is_available()` liefert `False`.

Lässt sich die venv nicht aktivieren:

```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

Die exakten Versionen aller Pakete stehen in `umgebung.txt`.

---

## Daten

Daten, Videos und Modellgewichte sind wegen Größe und Lizenz nicht im
Repository.

**GTSDB:** Download über das offizielle Archiv der Universität Kopenhagen
(https://erda.ku.dk/public/archives/ff17dc924eba88d5d01a807357d6614c/published-archive.html), Paket `FullIJCNN2013`.
Entpacken nach `daten/roh/FullIJCNN2013/`, dann:

```powershell
python code/gtsdb_to_yolo.py
python code/pruefe_konvertierung.py
```

Ergebnis: `daten/yolo/` mit 630 / 135 / 135 Bildern und einer `data.yaml`.

**Eigene Aufnahmen:** Das Rohvideo sowie die 48 annotierten Bilder mit ihren
Labels sind nicht enthalten. Prüf- und Fehlalarmbilder daraus liegen in
`ergebnisse/`. Wer eigenes Material testen will, legt das Video unter
`daten/video/` ab und passt die Pfade in `pipeline_video.py` an.

---

## Verwendung

**Training der Baseline:**

```powershell
yolo detect train model=yolo11s.pt data=daten/yolo/data.yaml epochs=150 imgsz=960 batch=8 workers=4 cache=True device=0 name=baseline
```

Dauer auf einer RTX 4070 Ti Super: rund 25 Minuten.

**Vergleich von Modellgröße und Auflösung** (n/s/m bei 960 px, s bei 640 und
1280 px):

```powershell
python code/vergleichslaeufe.py
```

**Auswertung auf eigenen Daten:**

```powershell
yolo detect val model=runs/detect/baseline/weights/best.pt data=daten/eigene/data.yaml imgsz=960 name=eigene_final
```

Der Pfad in `daten/eigene/data.yaml` ist absolut und muss an das eigene
System angepasst werden.

**Pipeline auf einem Video:**

```powershell
python code/pipeline_video.py
```

Schreibt ein Video mit eingezeichneten Detektionen und eine CSV-Datei mit der
Laufzeit je Bild nach `ergebnisse/`. Achtung: Bestehende Ausgabedateien
werden überschrieben.

**Abbildungen des Berichts neu erzeugen:**

```powershell
python code/erstelle_abbildungen.py
```

---

## Grenzen

- Die eigene Testmenge ist klein: 48 Bilder mit 70 Schildern aus einem Clip,
  der aus mehreren Fahrten mit einer Kamera zusammengeschnitten wurde.
  Unterschiede zwischen einzelnen Bedingungen sind nur grob deutbar.
- Echtzeit bedeutet hier: Verarbeitungszeit je Bild im Mittel unter dem
  Budget von 33,3 ms. Die Simulation verwirft keine Bilder.
- Die Genauigkeit gegen Labels wurde mit `INTER_AREA` gemessen. Für
  `INTER_LINEAR` gibt es nur das Indiz, dass die Zahl der Detektionen im
  Video praktisch gleich bleibt (5665 gegen 5669).
- Zeitmessungen schwanken zwischen Sitzungen um rund 10 %.

---

## Quellen

- Houben, S., Stallkamp, J., Salmen, J., Schlipsing, M. & Igel, C. (2013).
  Detection of Traffic Signs in Real-World Images: The German Traffic Sign
  Detection Benchmark. *International Joint Conference on Neural Networks
  (IJCNN 2013)*. https://doi.org/10.1109/IJCNN.2013.6706807
- Redmon, J., Divvala, S., Girshick, R. & Farhadi, A. (2016). You Only Look
  Once: Unified, Real-Time Object Detection. *2016 IEEE Conference on Computer
  Vision and Pattern Recognition (CVPR)*, 779–788.
  https://doi.org/10.1109/CVPR.2016.91
- Ultralytics YOLO11, https://github.com/ultralytics/ultralytics

## Lizenz

[Lizenz festlegen]

Ultralytics YOLO steht unter der AGPL-3.0. Wer dieses Projekt weitergibt
oder als Dienst betreibt, muss deren Bedingungen beachten. Der GTSDB ist frei
nutzbar, die Primärquelle soll zitiert werden.
