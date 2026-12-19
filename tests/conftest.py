import pytest

from virus_diag.dataset import generate_patients


@pytest.fixture
def patients_df():
    return generate_patients(n_patients=400, seed=0)


@pytest.fixture
def patients_csv(tmp_path, patients_df):
    path = tmp_path / "patients.csv"
    patients_df.to_csv(path, index=False)
    return path
