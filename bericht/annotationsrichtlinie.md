# Annotationsrichtlinie für die eigenen Aufnahmen

## Zweck

Die eigenen Einzelbilder werden von Hand annotiert, um die Erkennungsleistung
auf selbst aufgenommenem Material messbar zu machen. Damit der Vergleich mit
den Benchmark-Ergebnissen gültig ist, müssen die eigenen Annotationen denselben
Konventionen folgen wie die des GTSDB. Weicht die eigene Annotationspraxis ab,
misst der Vergleich die Unterschiede der Annotation statt der Modellleistung.

Diese Richtlinie wird vor Beginn festgelegt und während der Annotation nicht
geändert. Nachträgliche Änderungen erfordern eine erneute Durchsicht aller
bereits annotierten Bilder.

## Klassen

Es werden dieselben vier Grobkategorien verwendet wie im Training, in
derselben Reihenfolge:

| Index | Kategorie | Umfasst |
|-------|-----------|---------|
| 0 | verbot | Verbots- und Beschränkungszeichen |
| 1 | gefahr | Gefahrzeichen |
| 2 | gebot | Vorschriftzeichen mit Gebotscharakter |
| 3 | sonstige | Richtzeichen und übrige Zeichen |

Die Zuordnung einzelner Zeichen folgt der ReadMe des GTSDB, also derselben
Einteilung wie bei der Konvertierung der Trainingsdaten. Form und Farbe
entscheiden nicht. Folgende Zeichen gehören deshalb zu `sonstige`, obwohl
Form oder Farbe anderes nahelegen:

- Vorfahrtstraße (Klasse 12)
- Vorfahrt gewähren (Klasse 13), ein rotes Dreieck
- Stopp (Klasse 14)
- Verbot der Einfahrt (Klasse 17)
- Aufhebungszeichen (Klassen 6, 32, 41, 42)

## Was annotiert wird

Annotiert wird jedes Verkehrszeichen, das

- den vier Kategorien zuordenbar ist,
- vollständig oder überwiegend sichtbar ist,
- für die eigene Fahrtrichtung gilt oder quer zur Fahrbahn steht.

## Was nicht annotiert wird

- Zeichen, deren Rückseite zu sehen ist
- Zusatzzeichen unterhalb eines Hauptzeichens (sie erhalten keine eigene Box)
- Wegweiser, Ortstafeln und sonstige Beschilderung ohne Zeichencharakter
- Werbetafeln, Hinweisschilder privater Betreiber
- Zeichen auf Fahrzeugen oder Anhängern
- Zeichen, die auf dem Bildschirm nicht mehr als Zeichen erkennbar sind

## Grenzfälle

**Mindestgröße.** Zeichen unter 16 Pixeln Kantenlänge werden nicht annotiert.
Begründung: Unterhalb dieser Größe ist die Kategorie visuell nicht mehr sicher
bestimmbar, und eine unsichere Annotation verfälscht die Messung stärker als
eine fehlende. Der Schwellenwert wird im Bericht genannt.

**Verdeckung.** Ist ein Zeichen zu mehr als der Hälfte verdeckt, wird es nicht
annotiert. Bei geringerer Verdeckung umschließt die Box das gesamte Zeichen
einschließlich des verdeckten Teils.

**Bildrand.** Ragt ein Zeichen über den Bildrand hinaus, wird nur der sichtbare
Teil umschlossen. Ist weniger als die Hälfte im Bild, wird nicht annotiert.

**Mehrere Zeichen an einem Mast.** Jedes Zeichen erhält eine eigene Box.

**Unleserlich durch Bewegungsunschärfe.** Lässt sich die Kategorie nicht
bestimmen, wird nicht annotiert. Diese Fälle werden gezählt und im Bericht als
Einschränkung genannt.

## Box-Konvention

Die Box umschließt das Zeichen eng, einschließlich des farbigen Randes, aber
ohne Mast, Halterung und Schattenwurf. Angestrebt wird ein Abstand von höchstens
zwei Pixeln zwischen Zeichenkante und Boxkante.

## Werkzeug und Format

Annotiert wird mit labelme; die Annotationen werden ins YOLO-Format exportiert. Jede Labeldatei enthält je Objekt
eine Zeile:

    klasse x_mitte y_mitte breite hoehe

Alle Koordinaten sind auf die Bildbreite beziehungsweise Bildhöhe normiert und
liegen zwischen 0 und 1. Bilder ohne Verkehrszeichen behalten ihre leere
Labeldatei; sie sind gültige Negativbeispiele.

## Qualitätssicherung

1. Nach Abschluss der Annotation wird `pruefe_konvertierung.py` mit angepasstem
   Pfad auf den eigenen Datensatz angewendet, um die Boxen visuell zu prüfen.
2. Eine Stichprobe von zehn Bildern wird am Folgetag erneut annotiert und mit
   der ersten Fassung verglichen. Abweichungen werden notiert und im Bericht als
   Hinweis auf die Annotationsgüte genannt. (Im Projekt nicht durchgeführt.)

## Dokumentation für den Bericht

Festzuhalten sind: Anzahl der annotierten Bilder je Aufnahmebedingung, Anzahl
der Objekte je Kategorie, Anzahl der nicht annotierten Grenzfälle sowie die
verwendete Version dieser Richtlinie.

Da die Annotation von einer einzelnen Person ohne Zweitbegutachtung erfolgt,
ist keine Aussage zur Übereinstimmung zwischen mehreren Annotierenden möglich.
Dies ist im Kapitel zu den Grenzen der Untersuchung zu nennen.

