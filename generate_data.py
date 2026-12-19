"""Génère data/patients.csv (données patients simulées)."""

from virus_diag.dataset import save_patients

if __name__ == "__main__":
    print(f"Jeu de données écrit dans {save_patients()}")
