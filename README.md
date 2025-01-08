# Project_Assignment

Project – Algorithmic Trading
Der Einfluss  politischer Ereignisse auf Kryptowährungen und die Vorhersage des Bitcoin- Preises.

Mitglieder:
Aya  Alkhadra’a  s0590275
Nouran Alhabash s0592501
Mojeeb Al-Hazmi  s0588473 

Die Beschreibung :
untersucht den Einfluss politischer Ereignisse auf Kryptowährungen und entwickelt ein fortschrittliches Modell zur Vorhersage des Bitcoin-Preises. 
Die Methodik umfasst mehrere Schritte: Zunächst werden Handels- und Bitcoin-Datensätze geladen und nach Datum kombiniert.
Die Daten werden normalisiert und in einen Trainings- (80%) und einen Testdatensatz (20%) aufgeteilt. 
Ein hybrides Modell aus LSTM (Long Short-Term Memory) und Attention-Mechanismus wird entwickelt, 
das Dropout-Schichten und spezifische Aktivierungsfunktionen verwendet.
Dieses kombinierte Modell ermöglicht es, sowohl langfristige Abhängigkeiten in den Zeitreihendaten zu erfassen 
als auch relevante Informationen gezielt zu gewichten.
Das Modell nimmt als Input die Merkmale der vergangenen L Jahre und prognostiziert als Output den Markt- bzw. Wert für das gewählte Datum.
Das Training erfolgt unter Verwendung des Mean Squared Error (MSE) als Verlustfunktion, wobei der R2-Score zur Bewertung der Modell Leistung herangezogen wird.
Abschließend wird das Modell zur Vorhersage mit dem Testdatensatz eingesetzt.
Diese Studie liefert nicht nur Einblicke in die Wechselwirkungen zwischen politischen Ereignissen und Kryptowährung Kursen, 
sondern auch ein hochmodernes Werkzeug zur Preisprognose,
das auf fortschrittlichen Deep-Learning-Techniken basiert und potenziell genauere Vorhersagen ermöglicht als herkömmliche LSTM-Modelle allein.
 PS: Die Experimente sind im Bericht ausführlich untersucht, einschließlich der Ergebnisse und der Analyse