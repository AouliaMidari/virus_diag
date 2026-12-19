# virus_diag — Builder + Strategy

Implémentation des Design Patterns **Builder** et **Strategy** sur l'exercice VirusDiag
(Chapitre 9 : *Design patterns utiles pour les projets IA*).

Le projet construit un système de diagnostic automatique à partir de données patients
et de modèles de Machine Learning. Au départ, tout le pipeline était écrit à la suite
dans `trainer.py` (code procédural, voir [`legacy/trainer_procedural.py`](legacy/trainer_procedural.py)),
ce qui posait quatre problèmes :

| Problème de l'ancienne version | Solution dans la refonte |
|---|---|
| Couplage élevé entre les composants | Chaque étape est une méthode du Builder ; chaque algorithme est une Strategy indépendante |
| Étapes difficiles à tester séparément | 40 tests unitaires (`tests/`) : stratégies, étapes du Builder, produit final |
| Faible lisibilité | `trainer.py` se lit comme une recette : `load_data → split_data → … → build()` |
| Faible extensibilité | Nouveau modèle ou nouveau prétraitement = une nouvelle classe Strategy, sans modifier le Builder |

## Ce qui a été fait (ordre demandé)

1. **Classe Builder `VirusModelBuilder`** (`virus_diag/builder.py`) : construit le modèle étape par étape.
2. **Objet final `VirusDiagnosisSystem`** (`virus_diag/system.py`) : le produit complet (pipeline entraîné, variables, métriques, configuration) avec `diagnose()`, `predict()`, `save()` / `load()`.
3. **Implémentation du Builder** : chaque étape retourne `self` (appels chaînés) et vérifie que les étapes précédentes ont été faites, sinon elle lève une `BuilderError`.
4. **`trainer.py` modifié** : il n'utilise plus que le Builder et choisit les stratégies.

En plus, le **Strategy** (`virus_diag/strategies/`) rend interchangeables :

- l'imputation des valeurs manquantes : `MeanImputation`, `MedianImputation` ;
- la mise à l'échelle : `StandardScaling`, `MinMaxScaling`, `RobustScaling`, `NoScaling` ;
- le modèle : `LogisticRegressionStrategy`, `RandomForestStrategy`, `SVMStrategy`.

## Utilisation du Builder

```python
from virus_diag import VirusModelBuilder
from virus_diag.strategies import MedianImputation, StandardScaling, RandomForestStrategy

system = (
    VirusModelBuilder()
    .load_data("data/patients.csv")     # 1. chargement
    .split_data(test_size=0.2)          # 2. séparation train / test
    .clean_data(MedianImputation())     # 3. valeurs manquantes   (Strategy)
    .scale_features(StandardScaling())  # 4. mise à l'échelle     (Strategy)
    .set_model(RandomForestStrategy())  # 5. algorithme           (Strategy)
    .train()                            # 6. entraînement
    .evaluate()                         # 7. évaluation
    .build()                            # -> VirusDiagnosisSystem
)

system.diagnose({"age": 54, "temperature": 38.3, "saturation_o2": 95.0, ...})
# {'diagnostic': 'positif', 'probabilite': 0.954}
```

Pour changer d'algorithme, on remplace uniquement la stratégie passée à `set_model(...)`.

## Diagramme de classes

```mermaid
classDiagram
    direction LR
    class VirusModelBuilder {
        +load_data(source) VirusModelBuilder
        +split_data(test_size) VirusModelBuilder
        +clean_data(ImputationStrategy) VirusModelBuilder
        +scale_features(ScalingStrategy) VirusModelBuilder
        +set_model(ModelStrategy) VirusModelBuilder
        +train() VirusModelBuilder
        +evaluate() VirusModelBuilder
        +build() VirusDiagnosisSystem
        +reset()
    }
    class VirusDiagnosisSystem {
        +pipeline
        +feature_names
        +metrics
        +config
        +diagnose(patient) dict
        +predict(X)
        +predict_proba(X)
        +save(path)
        +load(path)$
    }
    class ImputationStrategy {
        <<abstract>>
        +create()
    }
    class ScalingStrategy {
        <<abstract>>
        +create()
    }
    class ModelStrategy {
        <<abstract>>
        +create()
    }
    ImputationStrategy <|-- MeanImputation
    ImputationStrategy <|-- MedianImputation
    ScalingStrategy <|-- StandardScaling
    ScalingStrategy <|-- MinMaxScaling
    ScalingStrategy <|-- RobustScaling
    ScalingStrategy <|-- NoScaling
    ModelStrategy <|-- LogisticRegressionStrategy
    ModelStrategy <|-- RandomForestStrategy
    ModelStrategy <|-- SVMStrategy
    trainer_py ..> VirusModelBuilder : dirige
    VirusModelBuilder ..> VirusDiagnosisSystem : construit
    VirusModelBuilder o-- ImputationStrategy
    VirusModelBuilder o-- ScalingStrategy
    VirusModelBuilder o-- ModelStrategy
```

Rôles des patterns :

| Pattern | Rôle | Classe |
|---|---|---|
| Builder | Builder | `VirusModelBuilder` |
| Builder | Produit | `VirusDiagnosisSystem` |
| Builder | Director (client qui enchaîne les étapes) | `trainer.py` (`build_system`) |
| Strategy | Interfaces | `ImputationStrategy`, `ScalingStrategy`, `ModelStrategy` |
| Strategy | Stratégies concrètes | `MedianImputation`, `StandardScaling`, `RandomForestStrategy`, … |
| Strategy | Contexte | `VirusModelBuilder` (n'utilise que les interfaces) |

## Structure du projet

```
virus_diag/
├── trainer.py                  # point d'entrée (utilise le Builder)
├── generate_data.py            # génère data/patients.csv
├── data/patients.csv           # 1000 patients simulés
├── virus_diag/
│   ├── builder.py              # VirusModelBuilder (Builder)
│   ├── system.py               # VirusDiagnosisSystem (produit final)
│   ├── dataset.py              # génération des données patients
│   └── strategies/
│       ├── preprocessing.py    # stratégies d'imputation et de mise à l'échelle
│       └── models.py           # stratégies de modèle
├── legacy/trainer_procedural.py  # ancienne version procédurale (comparaison)
└── tests/                      # tests unitaires pytest
```

## Lancer le projet

```bash
pip install -r requirements.txt

python trainer.py                          # compare les 3 modèles et garde le meilleur
python trainer.py --model rf               # un seul modèle
python trainer.py --model svm --scaling minmax --imputation mean

pytest                                     # lance les 40 tests
```

Exemple de sortie de `python trainer.py` :

```
modele                   accuracy precision  recall     f1  roc_auc
regression_logistique       0.860     0.873   0.765  0.816    0.918
random_forest               0.860     0.884   0.753  0.813    0.917
svm                         0.855     0.851   0.778  0.813    0.906
```

## Remarques

- Les données sont **simulées** (`virus_diag/dataset.py`) : aucune donnée réelle de patient.
- L'imputation et la mise à l'échelle sont apprises **uniquement sur le jeu d'entraînement**
  (dans un `Pipeline` scikit-learn), contrairement à l'ancienne version qui remplissait les
  valeurs manquantes avant la séparation train/test (fuite de données).
- Le rappel (`recall`) est affiché car, en diagnostic, un faux négatif (patient infecté
  non détecté) coûte plus cher qu'un faux positif.
