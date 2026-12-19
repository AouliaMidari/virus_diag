"""virus_diag : système de diagnostic automatique (Builder + Strategy)."""

from .builder import BuilderError, VirusModelBuilder
from .system import VirusDiagnosisSystem

__all__ = ["VirusModelBuilder", "VirusDiagnosisSystem", "BuilderError"]
