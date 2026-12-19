"""Tests du VirusModelBuilder : étapes, ordre et produit final."""

import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from virus_diag import BuilderError, VirusDiagnosisSystem, VirusModelBuilder
from virus_diag.strategies import (LogisticRegressionStrategy, MeanImputation,
                                   NoScaling, RandomForestStrategy,
                                   StandardScaling)


def full_build(source, model=None):
    return (VirusModelBuilder()
            .load_data(source)
            .split_data()
            .clean_data(MeanImputation())
            .scale_features(StandardScaling())
            .set_model(model or LogisticRegressionStrategy())
            .train()
            .evaluate()
            .build())


def test_full_chain_returns_system(patients_csv):
    system = full_build(patients_csv)
    assert isinstance(system, VirusDiagnosisSystem)
    assert set(system.metrics) == {"accuracy", "precision", "recall", "f1",
                                   "roc_auc"}
    assert system.config == {"imputation": "moyenne", "scaling": "standard",
                             "modele": "regression_logistique"}


def test_load_data_accepts_dataframe(patients_df):
    builder = VirusModelBuilder().load_data(patients_df)
    assert builder.completed_steps == ["load_data"]


def test_load_data_missing_file():
    with pytest.raises(FileNotFoundError):
        VirusModelBuilder().load_data("inexistant.csv")


def test_load_data_without_target(patients_df):
    with pytest.raises(ValueError):
        VirusModelBuilder().load_data(patients_df.drop(columns=["diagnostic"]))


def test_split_is_stratified(patients_df):
    builder = VirusModelBuilder().load_data(patients_df).split_data(test_size=0.25)
    assert len(builder._X_test) == pytest.approx(0.25 * len(builder._X), abs=1)
    assert builder._y_train.mean() == pytest.approx(builder._y_test.mean(),
                                                    abs=0.02)


@pytest.mark.parametrize("call", [
    lambda b: b.split_data(),
    lambda b: b.clean_data(),
    lambda b: b.train(),
    lambda b: b.evaluate(),
    lambda b: b.build(),
])
def test_steps_require_previous_steps(call):
    with pytest.raises(BuilderError):
        call(VirusModelBuilder())


def test_train_requires_model(patients_df):
    builder = (VirusModelBuilder().load_data(patients_df).split_data()
               .clean_data().scale_features())
    with pytest.raises(BuilderError):
        builder.train()


def test_build_requires_evaluate(patients_df):
    builder = (VirusModelBuilder().load_data(patients_df).split_data()
               .clean_data().scale_features()
               .set_model(LogisticRegressionStrategy()).train())
    with pytest.raises(BuilderError):
        builder.build()


def test_wrong_strategy_type_is_rejected(patients_df):
    builder = VirusModelBuilder().load_data(patients_df).split_data()
    with pytest.raises(TypeError):
        builder.clean_data(StandardScaling())


def test_default_strategies(patients_df):
    system = (VirusModelBuilder().load_data(patients_df).split_data()
              .clean_data().scale_features()
              .set_model(LogisticRegressionStrategy())
              .train().evaluate().build())
    assert system.config["imputation"] == "mediane"
    assert system.config["scaling"] == "standard"


def test_swapping_model_strategy(patients_df):
    """Strategy : on change d'algorithme sans toucher au Builder."""
    logreg = full_build(patients_df, LogisticRegressionStrategy())
    forest = full_build(patients_df, RandomForestStrategy(n_estimators=20))
    assert isinstance(logreg.pipeline.named_steps["model"], LogisticRegression)
    assert isinstance(forest.pipeline.named_steps["model"],
                      RandomForestClassifier)


def test_no_scaling_strategy(patients_df):
    system = (VirusModelBuilder().load_data(patients_df).split_data()
              .clean_data().scale_features(NoScaling())
              .set_model(RandomForestStrategy(n_estimators=20))
              .train().evaluate().build())
    assert system.pipeline.named_steps["scaler"] == "passthrough"


def test_builder_is_reset_after_build(patients_df):
    builder = VirusModelBuilder()
    first = (builder.load_data(patients_df).split_data().clean_data()
             .scale_features().set_model(LogisticRegressionStrategy())
             .train().evaluate().build())
    assert builder.completed_steps == []
    second = (builder.load_data(patients_df).split_data().clean_data()
              .scale_features().set_model(LogisticRegressionStrategy())
              .train().evaluate().build())
    assert first is not second


def test_imputer_learned_on_train_only(patients_df):
    """Pas de fuite : l'imputation est apprise sur le jeu d'entraînement."""
    builder = (VirusModelBuilder().load_data(patients_df).split_data()
               .clean_data(MeanImputation()).scale_features()
               .set_model(LogisticRegressionStrategy()).train())
    imputer = builder._pipeline.named_steps["imputer"]
    train_means = builder._X_train.mean().to_numpy()
    assert imputer.statistics_ == pytest.approx(train_means)
