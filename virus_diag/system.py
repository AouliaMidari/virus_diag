"""Produit final du Builder : VirusDiagnosisSystem.

C'est l'objet « complet » que le Builder assemble étape par étape. Il contient
le pipeline entraîné (imputation + mise à l'échelle + modèle), la liste des
variables attendues, les métriques d'évaluation et la configuration utilisée.
Il ne sait pas comment il a été construit : il sait seulement diagnostiquer.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd


class VirusDiagnosisSystem:
    """Système de diagnostic automatique prêt à l'emploi."""

    def __init__(self, pipeline, feature_names, metrics, config):
        self.pipeline = pipeline
        self.feature_names = list(feature_names)
        self.metrics = dict(metrics)
        self.config = dict(config)

    # ------------------------------------------------------------------ #
    # Prédiction
    # ------------------------------------------------------------------ #
    def _as_frame(self, X) -> pd.DataFrame:
        if isinstance(X, dict):
            X = pd.DataFrame([X])
        elif not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=self.feature_names)
        unknown = set(X.columns) - set(self.feature_names)
        if unknown:
            raise ValueError(f"Variables inconnues : {sorted(unknown)}")
        # Une variable absente devient NaN : l'imputation la remplacera.
        return X.reindex(columns=self.feature_names)

    def predict(self, X) -> np.ndarray:
        """Classe prédite (1 = infecté, 0 = non infecté)."""
        return self.pipeline.predict(self._as_frame(X))

    def predict_proba(self, X) -> np.ndarray:
        """Probabilité d'être infecté."""
        return self.pipeline.predict_proba(self._as_frame(X))[:, 1]

    def diagnose(self, patient: dict, threshold: float = 0.5) -> dict:
        """Diagnostic lisible pour un patient donné sous forme de dictionnaire."""
        proba = float(self.predict_proba(patient)[0])
        return {
            "diagnostic": "positif" if proba >= threshold else "negatif",
            "probabilite": round(proba, 3),
        }

    # ------------------------------------------------------------------ #
    # Description et persistance
    # ------------------------------------------------------------------ #
    def summary(self) -> str:
        lignes = ["VirusDiagnosisSystem"]
        lignes += [f"  {etape:<12}: {nom}" for etape, nom in self.config.items()]
        lignes += [f"  {nom:<12}: {valeur:.3f}"
                   for nom, valeur in self.metrics.items()]
        return "\n".join(lignes)

    def save(self, path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        return path

    @staticmethod
    def load(path) -> "VirusDiagnosisSystem":
        system = joblib.load(path)
        if not isinstance(system, VirusDiagnosisSystem):
            raise TypeError(f"{path} ne contient pas un VirusDiagnosisSystem")
        return system

    def __repr__(self) -> str:
        return (f"VirusDiagnosisSystem(modele={self.config.get('modele')}, "
                f"f1={self.metrics.get('f1', float('nan')):.3f})")
