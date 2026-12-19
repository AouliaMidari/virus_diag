"""Design Pattern Strategy — stratégies de modèle de Machine Learning.

ModelStrategy est l'interface commune ; chaque classe concrète encapsule un
algorithme (et ses hyperparamètres). Pour essayer un nouveau modèle, il suffit
d'ajouter une classe ici : ni le Builder ni trainer.py ne changent
(principe ouvert/fermé).
"""

from abc import ABC, abstractmethod

from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC


class ModelStrategy(ABC):
    """Interface Strategy : algorithme de classification."""

    name: str = "modele"

    def __init__(self, random_state: int = 42):
        self.random_state = random_state

    @abstractmethod
    def create(self):
        """Retourne un estimateur scikit-learn non entraîné."""

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}()"


class LogisticRegressionStrategy(ModelStrategy):
    """Régression logistique : modèle linéaire simple et interprétable."""

    name = "regression_logistique"

    def __init__(self, C: float = 1.0, random_state: int = 42):
        super().__init__(random_state)
        self.C = C

    def create(self):
        return LogisticRegression(C=self.C, max_iter=1000,
                                  random_state=self.random_state)


class RandomForestStrategy(ModelStrategy):
    """Forêt aléatoire : ensemble d'arbres de décision."""

    name = "random_forest"

    def __init__(self, n_estimators: int = 200, max_depth=None,
                 random_state: int = 42):
        super().__init__(random_state)
        self.n_estimators = n_estimators
        self.max_depth = max_depth

    def create(self):
        return RandomForestClassifier(n_estimators=self.n_estimators,
                                      max_depth=self.max_depth,
                                      random_state=self.random_state)


class SVMStrategy(ModelStrategy):
    """Machine à vecteurs de support (noyau RBF)."""

    name = "svm"

    def __init__(self, C: float = 1.0, kernel: str = "rbf",
                 random_state: int = 42):
        super().__init__(random_state)
        self.C = C
        self.kernel = kernel

    def create(self):
        # Un SVC ne donne pas de probabilité : on le calibre pour obtenir
        # une probabilité de diagnostic (remplace SVC(probability=True),
        # déprécié dans les versions récentes de scikit-learn).
        svc = SVC(C=self.C, kernel=self.kernel, random_state=self.random_state)
        return CalibratedClassifierCV(svc, ensemble=False)
