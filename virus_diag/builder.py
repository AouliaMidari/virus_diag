"""Design Pattern Builder : VirusModelBuilder.

Le Builder construit le VirusDiagnosisSystem étape par étape :

    load_data -> split_data -> clean_data -> scale_features
              -> set_model -> train -> evaluate -> build

Chaque étape :
  * fait une seule chose (testable séparément) ;
  * retourne ``self`` pour pouvoir chaîner les appels (interface fluide) ;
  * vérifie que les étapes dont elle dépend ont déjà été faites.

Les étapes clean_data, scale_features et set_model reçoivent une *stratégie*
(Design Pattern Strategy) : le Builder ne connaît que l'interface, jamais
l'algorithme concret.
"""

from pathlib import Path

import pandas as pd
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from .dataset import TARGET
from .strategies import (ImputationStrategy, MedianImputation, ModelStrategy,
                         ScalingStrategy, StandardScaling)
from .system import VirusDiagnosisSystem


class BuilderError(RuntimeError):
    """Levée quand une étape est appelée dans le mauvais ordre."""


class VirusModelBuilder:
    """Construit un VirusDiagnosisSystem complet, étape par étape."""

    def __init__(self):
        self.reset()

    # ------------------------------------------------------------------ #
    # Outils internes
    # ------------------------------------------------------------------ #
    def reset(self) -> "VirusModelBuilder":
        """Remet le Builder à zéro pour construire un nouveau système."""
        self._done = []
        self._X = self._y = None
        self._X_train = self._X_test = None
        self._y_train = self._y_test = None
        self._imputation = None
        self._scaling = None
        self._model = None
        self._pipeline = None
        self._metrics = None
        return self

    def _require(self, step: str, *required: str) -> None:
        missing = [r for r in required if r not in self._done]
        if missing:
            raise BuilderError(
                f"Impossible d'exécuter '{step}' : étape(s) manquante(s) "
                f"{missing}. Ordre attendu : load_data -> split_data -> "
                f"clean_data -> scale_features -> set_model -> train -> "
                f"evaluate -> build"
            )

    def _mark(self, step: str) -> "VirusModelBuilder":
        if step not in self._done:
            self._done.append(step)
        return self

    @property
    def completed_steps(self) -> list:
        return list(self._done)

    # ------------------------------------------------------------------ #
    # Étapes de construction
    # ------------------------------------------------------------------ #
    def load_data(self, source, target: str = TARGET) -> "VirusModelBuilder":
        """Étape 1 : charge les données patients (chemin CSV ou DataFrame)."""
        self.reset()
        if isinstance(source, pd.DataFrame):
            df = source.copy()
        else:
            path = Path(source)
            if not path.exists():
                raise FileNotFoundError(f"Fichier introuvable : {path}")
            df = pd.read_csv(path)

        if target not in df.columns:
            raise ValueError(f"Colonne cible '{target}' absente des données")

        df = df.drop_duplicates()
        df = df.dropna(subset=[target])  # un patient sans étiquette est inutile
        self._X = df.drop(columns=[target])
        self._y = df[target].astype(int)
        return self._mark("load_data")

    def split_data(self, test_size: float = 0.2,
                   random_state: int = 42) -> "VirusModelBuilder":
        """Étape 2 : sépare entraînement / test (stratifié sur la cible)."""
        self._require("split_data", "load_data")
        (self._X_train, self._X_test,
         self._y_train, self._y_test) = train_test_split(
            self._X, self._y, test_size=test_size,
            random_state=random_state, stratify=self._y)
        return self._mark("split_data")

    def clean_data(self, strategy: ImputationStrategy = None
                   ) -> "VirusModelBuilder":
        """Étape 3 : choisit la stratégie de traitement des valeurs manquantes.

        L'imputation sera apprise uniquement sur les données d'entraînement
        (dans train), ce qui évite toute fuite d'information vers le test.
        """
        self._require("clean_data", "split_data")
        strategy = strategy or MedianImputation()
        if not isinstance(strategy, ImputationStrategy):
            raise TypeError("clean_data attend une ImputationStrategy")
        self._imputation = strategy
        return self._mark("clean_data")

    def scale_features(self, strategy: ScalingStrategy = None
                       ) -> "VirusModelBuilder":
        """Étape 4 : choisit la stratégie de mise à l'échelle."""
        self._require("scale_features", "clean_data")
        strategy = strategy or StandardScaling()
        if not isinstance(strategy, ScalingStrategy):
            raise TypeError("scale_features attend une ScalingStrategy")
        self._scaling = strategy
        return self._mark("scale_features")

    def set_model(self, strategy: ModelStrategy) -> "VirusModelBuilder":
        """Étape 5 : choisit l'algorithme de classification."""
        self._require("set_model", "scale_features")
        if not isinstance(strategy, ModelStrategy):
            raise TypeError("set_model attend une ModelStrategy")
        self._model = strategy
        return self._mark("set_model")

    def train(self) -> "VirusModelBuilder":
        """Étape 6 : assemble le pipeline et l'entraîne sur le jeu d'entraînement."""
        self._require("train", "set_model")
        self._pipeline = Pipeline([
            ("imputer", self._imputation.create()),
            ("scaler", self._scaling.create()),
            ("model", self._model.create()),
        ])
        self._pipeline.fit(self._X_train, self._y_train)
        return self._mark("train")

    def evaluate(self) -> "VirusModelBuilder":
        """Étape 7 : mesure les performances sur le jeu de test."""
        self._require("evaluate", "train")
        y_pred = self._pipeline.predict(self._X_test)
        y_proba = self._pipeline.predict_proba(self._X_test)[:, 1]
        self._metrics = {
            "accuracy": accuracy_score(self._y_test, y_pred),
            "precision": precision_score(self._y_test, y_pred, zero_division=0),
            # Le rappel compte beaucoup en diagnostic : un faux négatif
            # = un patient infecté renvoyé chez lui.
            "recall": recall_score(self._y_test, y_pred, zero_division=0),
            "f1": f1_score(self._y_test, y_pred, zero_division=0),
            "roc_auc": roc_auc_score(self._y_test, y_proba),
        }
        return self._mark("evaluate")

    def build(self) -> VirusDiagnosisSystem:
        """Étape finale : retourne le produit et remet le Builder à zéro."""
        self._require("build", "train", "evaluate")
        system = VirusDiagnosisSystem(
            pipeline=self._pipeline,
            feature_names=self._X.columns,
            metrics=self._metrics,
            config={
                "imputation": self._imputation.name,
                "scaling": self._scaling.name,
                "modele": self._model.name,
            },
        )
        self.reset()
        return system
