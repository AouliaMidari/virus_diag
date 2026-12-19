"""trainer.py — entraînement du système virus_diag avec le Builder.

Avant : tout le pipeline était écrit à la suite dans ce fichier
(voir legacy/trainer_procedural.py).
Après : trainer.py ne fait plus qu'orchestrer le VirusModelBuilder et choisir
les stratégies. Il joue le rôle du « Director » du pattern Builder.

Exemples :
    python trainer.py                       # compare les 3 modèles, garde le meilleur
    python trainer.py --model rf            # uniquement la forêt aléatoire
    python trainer.py --model svm --scaling minmax --imputation mean
"""

import argparse
from pathlib import Path

from virus_diag import VirusDiagnosisSystem, VirusModelBuilder
from virus_diag.dataset import DEFAULT_PATH, save_patients
from virus_diag.strategies import (LogisticRegressionStrategy, MeanImputation,
                                   MedianImputation, MinMaxScaling, NoScaling,
                                   RandomForestStrategy, RobustScaling,
                                   StandardScaling, SVMStrategy)

# Catalogue des stratégies disponibles (Strategy) : ajouter une entrée suffit
# pour proposer un nouvel algorithme, sans toucher au Builder.
MODELS = {
    "logreg": LogisticRegressionStrategy,
    "rf": RandomForestStrategy,
    "svm": SVMStrategy,
}
SCALINGS = {
    "standard": StandardScaling,
    "minmax": MinMaxScaling,
    "robust": RobustScaling,
    "none": NoScaling,
}
IMPUTATIONS = {
    "median": MedianImputation,
    "mean": MeanImputation,
}

EXEMPLE_PATIENT = {
    "age": 54, "temperature": 38.3, "saturation_o2": 95.0,
    "frequence_cardiaque": 92, "toux": 1, "fatigue": 1, "perte_odorat": 0,
    "globules_blancs": 9.8, "crp": 30.0,
}


def build_system(data_path, model, scaling, imputation,
                 test_size=0.2) -> VirusDiagnosisSystem:
    """Construit un système complet, étape par étape, avec le Builder."""
    return (
        VirusModelBuilder()
        .load_data(data_path)
        .split_data(test_size=test_size)
        .clean_data(imputation)
        .scale_features(scaling)
        .set_model(model)
        .train()
        .evaluate()
        .build()
    )


def parse_args():
    parser = argparse.ArgumentParser(description="Entraînement virus_diag")
    parser.add_argument("--data", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--model", choices=[*MODELS, "all"], default="all")
    parser.add_argument("--scaling", choices=SCALINGS, default="standard")
    parser.add_argument("--imputation", choices=IMPUTATIONS, default="median")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--output", type=Path,
                        default=Path("models/virus_diag.joblib"))
    return parser.parse_args()


def main():
    args = parse_args()

    if not args.data.exists():
        print(f"Données absentes, génération de {args.data} ...")
        save_patients(args.data)

    noms = list(MODELS) if args.model == "all" else [args.model]
    systemes = {}
    for nom in noms:
        systemes[nom] = build_system(
            data_path=args.data,
            model=MODELS[nom](),
            scaling=SCALINGS[args.scaling](),
            imputation=IMPUTATIONS[args.imputation](),
            test_size=args.test_size,
        )

    print(f"\n{'modele':<24}{'accuracy':>9}{'precision':>10}"
          f"{'recall':>8}{'f1':>7}{'roc_auc':>9}")
    for system in systemes.values():
        m = system.metrics
        print(f"{system.config['modele']:<24}{m['accuracy']:>9.3f}"
              f"{m['precision']:>10.3f}{m['recall']:>8.3f}"
              f"{m['f1']:>7.3f}{m['roc_auc']:>9.3f}")

    # Meilleur système selon le F1 (puis le rappel en cas d'égalité)
    best = max(systemes.values(),
               key=lambda s: (s.metrics["f1"], s.metrics["recall"]))
    print(f"\nSystème retenu :\n{best.summary()}")

    chemin = best.save(args.output)
    print(f"\nModèle sauvegardé dans {chemin}")

    print(f"\nExemple de diagnostic : {best.diagnose(EXEMPLE_PATIENT)}")


if __name__ == "__main__":
    main()
