"""Design Pattern Strategy — stratégies de prétraitement.

Deux familles d'algorithmes interchangeables :

* ImputationStrategy : comment remplacer les valeurs manquantes ;
* ScalingStrategy    : comment mettre les variables à la même échelle.

Chaque famille définit une interface commune (classe abstraite) et plusieurs
stratégies concrètes. Le Builder ne connaît que l'interface : on peut changer
d'algorithme sans modifier une seule ligne du Builder.
"""

from abc import ABC, abstractmethod

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler


# --------------------------------------------------------------------------- #
# Imputation des valeurs manquantes
# --------------------------------------------------------------------------- #
class ImputationStrategy(ABC):
    """Interface Strategy : remplacement des valeurs manquantes."""

    name: str = "imputation"

    @abstractmethod
    def create(self):
        """Retourne le transformateur scikit-learn correspondant."""


class MeanImputation(ImputationStrategy):
    """Remplace chaque valeur manquante par la moyenne de la colonne."""

    name = "moyenne"

    def create(self):
        return SimpleImputer(strategy="mean")


class MedianImputation(ImputationStrategy):
    """Remplace par la médiane (robuste aux valeurs extrêmes)."""

    name = "mediane"

    def create(self):
        return SimpleImputer(strategy="median")


# --------------------------------------------------------------------------- #
# Mise à l'échelle des variables
# --------------------------------------------------------------------------- #
class ScalingStrategy(ABC):
    """Interface Strategy : normalisation des variables."""

    name: str = "scaling"

    @abstractmethod
    def create(self):
        """Retourne le transformateur scikit-learn (ou "passthrough")."""


class StandardScaling(ScalingStrategy):
    """Centre-réduit : moyenne 0, écart-type 1."""

    name = "standard"

    def create(self):
        return StandardScaler()


class MinMaxScaling(ScalingStrategy):
    """Ramène chaque variable dans l'intervalle [0, 1]."""

    name = "minmax"

    def create(self):
        return MinMaxScaler()


class RobustScaling(ScalingStrategy):
    """Utilise médiane et écart interquartile (peu sensible aux outliers)."""

    name = "robust"

    def create(self):
        return RobustScaler()


class NoScaling(ScalingStrategy):
    """Aucune mise à l'échelle (utile pour les modèles à base d'arbres)."""

    name = "aucune"

    def create(self):
        return "passthrough"
