"""
Erzeugt die beiden selbst gezeichneten Abbildungen des Projektberichts.

    Abb. 1  Projektverlauf nach Kalenderwochen (Gantt-Diagramm)
    Abb. 3  Erkennungsquote nach Aufnahmebedingung

Die Werte sind fest eingetragen:
  - Abb. 1 aus dem Projektplan (Excel-Gantt-Diagramm, KW 35 bis 49 / 2026)
  - Abb. 3 aus den Konfusionsmatrizen der Laeufe bed_trocken, bed_daemmerung,
    bed_regen und bed_nacht (Konfidenz >= 0,25, IoU 0,45)

Aufruf (aus dem Projektverzeichnis):
    python code/erstelle_abbildungen.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

AUSGABE = Path("ergebnisse/abbildungen")
CM = 1 / 2.54  # Zentimeter in Zoll

# ----------------------------------------------------------------------
# Abb. 1: Projektverlauf
# ----------------------------------------------------------------------
PHASEN = [
    ("1. Projektinitialisierung", [
        ("Projektplanung", 35, 36),
        ("Arbeitsumgebung einrichten", 35, 36)]),
    ("2. Datengrundlage", [
        ("GTSDB konvertieren", 36, 36),
        ("Dashcam-Aufnahmen", 37, 43),
        ("Annotationsrichtlinie", 42, 42),
        ("Frames aufbereiten", 43, 43),
        ("Manuelle Annotation", 44, 45)]),
    ("3. Modellentwicklung", [
        ("Baseline-Training", 36, 36),
        ("Auswertung Testsplit", 37, 37),
        ("Vergleichsläufe", 46, 46)]),
    ("4. Integration und Evaluation", [
        ("Pipeline entwickeln", 38, 41),
        ("Laufzeitmessung", 42, 43),
        ("Qualitative Fehleranalyse", 45, 46),
        ("Messung eigenes Material", 46, 46)]),
    ("5. Dokumentation und Abgabe", [
        ("Einleitung und Forschungsfragen", 37, 37),
        ("Grundlagenkapitel", 46, 47),
        ("Durchführung und Ergebnisse", 46, 48),
        ("Bereitstellung Demo-Video", 47, 48),
        ("Formalia und Korrektur", 48, 48),
        ("Abgabe", 49, 49)]),
]


def abb_projektverlauf(ziel):
    zeilen = []
    for phase, aufgaben in PHASEN:
        zeilen.append((phase, None, None))
        zeilen.extend(aufgaben)
    n = len(zeilen)

    fig, ax = plt.subplots(figsize=(17 * CM, 11 * CM), dpi=250)
    for i, (name, von, bis) in enumerate(zeilen):
        y = n - 1 - i
        if von is None:  # Phasenzeile grau hinterlegen
            ax.axhspan(y - 0.5, y + 0.5, color="#e6e6e6", zorder=0)
        else:
            ax.barh(y, bis - von + 1, left=von - 0.5, height=0.6,
                    color="#4a4a4a", zorder=2)

    ax.set_yticks(range(n))
    ax.set_yticklabels([z[0] for z in reversed(zeilen)], fontsize=7.5)
    for beschriftung, zeile in zip(ax.get_yticklabels(), reversed(zeilen)):
        if zeile[1] is None:
            beschriftung.set_fontweight("bold")
    ax.set_xticks(range(35, 50))
    ax.set_xticklabels([str(k) for k in range(35, 50)], fontsize=7.5)
    ax.set_xlim(34.5, 49.5)
    ax.set_ylim(-0.5, n - 0.5)
    ax.set_xlabel("Kalenderwoche 2026", fontsize=8)
    ax.xaxis.grid(True, linewidth=0.4, alpha=0.6)
    ax.set_axisbelow(True)
    for seite in ("top", "right"):
        ax.spines[seite].set_visible(False)
    ax.tick_params(axis="y", length=0)
    plt.tight_layout()
    plt.savefig(ziel)
    plt.close(fig)


# ----------------------------------------------------------------------
# Abb. 3: Erkennungsquote nach Aufnahmebedingung
# ----------------------------------------------------------------------
BEDINGUNGEN = [  # (Name, erkannt, vorhanden, Fehlalarme)
    ("Trocken", 21, 27, 0),
    ("Dämmerung", 7, 12, 3),
    ("Regen", 12, 20, 5),
    ("Nacht", 4, 11, 0),
]


def abb_erkennungsquote(ziel):
    namen = [b[0] for b in BEDINGUNGEN]
    quoten = [b[1] / b[2] * 100 for b in BEDINGUNGEN]

    fig, ax = plt.subplots(figsize=(7, 4), dpi=200)
    balken = ax.bar(namen, quoten,
                    color=["#4a4a4a", "#7a7a7a", "#9a9a9a", "#c4c4c4"],
                    edgecolor="black", linewidth=0.6)
    for b, (_, erkannt, gesamt, fehl) in zip(balken, BEDINGUNGEN):
        endung = "" if fehl == 1 else "e"
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5,
                f"{erkannt} von {gesamt}\n{fehl} Fehlalarm{endung}",
                ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Erkennungsquote in %")
    for seite in ("top", "right"):
        ax.spines[seite].set_visible(False)
    ax.yaxis.grid(True, linewidth=0.4, alpha=0.6)
    ax.set_axisbelow(True)
    plt.tight_layout()
    plt.savefig(ziel)
    plt.close(fig)


def main():
    AUSGABE.mkdir(parents=True, exist_ok=True)
    abb_projektverlauf(AUSGABE / "abb1_projektverlauf.png")
    abb_erkennungsquote(AUSGABE / "abb3_erkennungsquote_bedingung.png")
    print(f"Abbildungen gespeichert in {AUSGABE}")


if __name__ == "__main__":
    main()
