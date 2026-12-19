"""Stratégies interchangeables (Design Pattern Strategy)."""

from .models import (LogisticRegressionStrategy, ModelStrategy,
                     RandomForestStrategy, SVMStrategy)
from .preprocessing import (ImputationStrategy, MeanImputation,
                            MedianImputation, MinMaxScaling, NoScaling,
                            RobustScaling, ScalingStrategy, StandardScaling)

__all__ = [
    "ImputationStrategy", "MeanImputation", "MedianImputation",
    "ScalingStrategy", "StandardScaling", "MinMaxScaling", "RobustScaling",
    "NoScaling",
    "ModelStrategy", "LogisticRegressionStrategy", "RandomForestStrategy",
    "SVMStrategy",
]
