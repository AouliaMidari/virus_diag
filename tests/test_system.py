"""Tests du produit final VirusDiagnosisSystem."""

import pytest

from virus_diag import VirusDiagnosisSystem, VirusModelBuilder
from virus_diag.strategies import RandomForestStrategy

PATIENT_MALADE = {
    "age": 54, "temperature": 39.4, "saturation_o2": 91.0,
    "frequence_cardiaque": 108, "toux": 1, "fatigue": 1, "perte_odorat": 1,
    "globules_blancs": 13.0, "crp": 80.0,
}
PATIENT_SAIN = {
    "age": 30, "temperature": 36.8, "saturation_o2": 98.5,
    "frequence_cardiaque": 72, "toux": 0, "fatigue": 0, "perte_odorat": 0,
    "globules_blancs": 6.5, "crp": 3.0,
}


@pytest.fixture
def system(patients_df):
    return (VirusModelBuilder().load_data(patients_df).split_data()
            .clean_data().scale_features()
            .set_model(RandomForestStrategy(n_estimators=50))
            .train().evaluate().build())


def test_metrics_are_good_on_synthetic_data(system):
    assert system.metrics["accuracy"] > 0.75
    assert system.metrics["roc_auc"] > 0.8


def test_diagnose_obvious_cases(system):
    assert system.diagnose(PATIENT_MALADE)["diagnostic"] == "positif"
    assert system.diagnose(PATIENT_SAIN)["diagnostic"] == "negatif"


def test_diagnose_output_format(system):
    result = system.diagnose(PATIENT_MALADE)
    assert set(result) == {"diagnostic", "probabilite"}
    assert 0.0 <= result["probabilite"] <= 1.0


def test_missing_measure_is_imputed(system):
    patient = dict(PATIENT_MALADE)
    del patient["crp"]
    assert system.diagnose(patient)["diagnostic"] in {"positif", "negatif"}


def test_unknown_feature_is_rejected(system):
    with pytest.raises(ValueError):
        system.diagnose({**PATIENT_SAIN, "groupe_sanguin": "A"})


def test_save_and_load(system, tmp_path, patients_df):
    path = system.save(tmp_path / "model.joblib")
    loaded = VirusDiagnosisSystem.load(path)
    X = patients_df.drop(columns=["diagnostic"]).head(20)
    assert (loaded.predict(X) == system.predict(X)).all()
    assert loaded.metrics == system.metrics


def test_summary_mentions_configuration(system):
    text = system.summary()
    assert "random_forest" in text and "f1" in text
