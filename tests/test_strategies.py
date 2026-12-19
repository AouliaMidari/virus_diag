"""Chaque stratégie se teste seule, sans Builder ni données."""

import pytest
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler
from sklearn.svm import SVC

from virus_diag.strategies import (ImputationStrategy, LogisticRegressionStrategy,
                                   MeanImputation, MedianImputation,
                                   MinMaxScaling, ModelStrategy, NoScaling,
                                   RandomForestStrategy, RobustScaling,
                                   ScalingStrategy, StandardScaling, SVMStrategy)


@pytest.mark.parametrize("interface", [ImputationStrategy, ScalingStrategy,
                                       ModelStrategy])
def test_interfaces_are_abstract(interface):
    with pytest.raises(TypeError):
        interface()


@pytest.mark.parametrize("strategy, expected", [
    (MeanImputation(), "mean"),
    (MedianImputation(), "median"),
])
def test_imputation_strategies(strategy, expected):
    imputer = strategy.create()
    assert isinstance(imputer, SimpleImputer)
    assert imputer.strategy == expected


@pytest.mark.parametrize("strategy, expected", [
    (StandardScaling(), StandardScaler),
    (MinMaxScaling(), MinMaxScaler),
    (RobustScaling(), RobustScaler),
])
def test_scaling_strategies(strategy, expected):
    assert isinstance(strategy.create(), expected)


def test_no_scaling_is_passthrough():
    assert NoScaling().create() == "passthrough"


@pytest.mark.parametrize("strategy, expected", [
    (LogisticRegressionStrategy(), LogisticRegression),
    (RandomForestStrategy(), RandomForestClassifier),
    (SVMStrategy(), CalibratedClassifierCV),
])
def test_model_strategies(strategy, expected):
    assert isinstance(strategy.create(), expected)


def test_model_strategy_keeps_hyperparameters():
    model = RandomForestStrategy(n_estimators=10, max_depth=3).create()
    assert model.n_estimators == 10 and model.max_depth == 3


def test_svm_is_calibrated_svc():
    model = SVMStrategy(C=2.0).create()
    assert isinstance(model.estimator, SVC) and model.estimator.C == 2.0


def test_each_call_returns_a_new_estimator():
    strategy = LogisticRegressionStrategy()
    assert strategy.create() is not strategy.create()
