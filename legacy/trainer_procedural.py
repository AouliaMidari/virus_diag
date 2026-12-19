"""ANCIENNE VERSION (avant refonte) — gardée seulement pour comparaison.

Tout le pipeline est écrit à la suite, sans structure :
  - couplage élevé : chargement, nettoyage, modèle et évaluation sont mélangés ;
  - impossible de tester une étape seule (pas de fonctions ni de classes) ;
  - pour changer de modèle ou de normalisation, il faut modifier le code ;
  - les valeurs manquantes sont remplacées avant la séparation train/test,
    donc le jeu de test « fuit » dans l'entraînement.

La version refondue est dans trainer.py (Builder + Strategy).
"""

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("data/patients.csv")
df = df.drop_duplicates()
df = df.fillna(df.mean())

X = df.drop(columns=["diagnostic"])
y = df["diagnostic"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("accuracy", accuracy_score(y_test, y_pred))
print("recall", recall_score(y_test, y_pred))
print("f1", f1_score(y_test, y_pred))

joblib.dump(model, "model.joblib")
joblib.dump(scaler, "scaler.joblib")
