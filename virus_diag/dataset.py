"""Génération d'un jeu de données patients synthétique pour le projet virus_diag.

Les données sont simulées (aucune donnée réelle) : chaque ligne est un patient
avec des mesures cliniques, et la colonne cible ``diagnostic`` vaut 1 si le
patient est infecté par le virus, 0 sinon. Environ 5 % de valeurs manquantes
sont ajoutées pour que l'étape de nettoyage (imputation) ait un vrai rôle.

Utilisation :
    python generate_data.py                 # écrit data/patients.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = [
    "age",
    "temperature",
    "saturation_o2",
    "frequence_cardiaque",
    "toux",
    "fatigue",
    "perte_odorat",
    "globules_blancs",
    "crp",
]
TARGET = "diagnostic"
DEFAULT_PATH = Path(__file__).resolve().parent.parent / "data" / "patients.csv"


def generate_patients(n_patients: int = 1000, seed: int = 42,
                      missing_rate: float = 0.05) -> pd.DataFrame:
    """Retourne un DataFrame de ``n_patients`` patients simulés."""
    rng = np.random.default_rng(seed)

    infecte = rng.random(n_patients) < 0.4  # ~40 % de patients infectés

    age = rng.integers(18, 90, n_patients)
    temperature = np.where(infecte, rng.normal(38.1, 0.9, n_patients),
                           rng.normal(37.2, 0.6, n_patients))
    saturation = np.where(infecte, rng.normal(95.3, 2.6, n_patients),
                          rng.normal(97.2, 1.6, n_patients))
    freq_card = np.where(infecte, rng.normal(90, 14, n_patients),
                         rng.normal(80, 12, n_patients))
    toux = (rng.random(n_patients) < np.where(infecte, 0.60, 0.30)).astype(int)
    fatigue = (rng.random(n_patients) < np.where(infecte, 0.60, 0.40)).astype(int)
    perte_odorat = (rng.random(n_patients) < np.where(infecte, 0.30, 0.05)).astype(int)
    globules_blancs = np.where(infecte, rng.normal(9.5, 2.8, n_patients),
                               rng.normal(7.5, 2.0, n_patients))
    crp = np.where(infecte, rng.gamma(3.0, 10.0, n_patients),
                   rng.gamma(2.0, 6.0, n_patients))

    df = pd.DataFrame({
        "age": age,
        "temperature": temperature.round(1),
        "saturation_o2": saturation.clip(80, 100).round(1),
        "frequence_cardiaque": freq_card.round(0),
        "toux": toux,
        "fatigue": fatigue,
        "perte_odorat": perte_odorat,
        "globules_blancs": globules_blancs.clip(2, 25).round(1),
        "crp": crp.round(1),
        TARGET: infecte.astype(int),
    })

    # ~5 % d'étiquettes bruitées (erreurs de diagnostic dans les données)
    bruit = rng.random(n_patients) < 0.05
    df.loc[bruit, TARGET] = 1 - df.loc[bruit, TARGET]

    # Valeurs manquantes sur les mesures continues (capteurs / examens absents)
    for col in ["temperature", "saturation_o2", "globules_blancs", "crp"]:
        mask = rng.random(n_patients) < missing_rate
        df.loc[mask, col] = np.nan

    return df


def save_patients(path: Path = DEFAULT_PATH, **kwargs) -> Path:
    """Génère le jeu de données et l'écrit en CSV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    generate_patients(**kwargs).to_csv(path, index=False)
    return path
