# Sujet 3 : GARCH et volatilité stochastique pour les rendements haute fréquence

Le cours a montré le lien entre les modèles à volatilité stochastique et le GARCH : quand la fréquence d'échantillonnage augmente, les paramètres du GARCH convergent vers ceux du modèle à volatilité stochastique. Ce sujet vérifie ce lien et mesure l'utilité du GARCH pour des rendements haute fréquence.

## Questions

Sur des données simulées :

1. Simuler un modèle à volatilité stochastique à haute fréquence, puis ajuster un GARCH sur les séries sous-échantillonnées à plusieurs fréquences.
2. Les paramètres convergent-ils quand la fréquence augmente, comme le prévoit la théorie ?
3. Répéter l'expérience pour mesurer la variabilité des estimations.

Sur des données réelles (Bitcoin toutes les 5 minutes, de 2018 à 2024) :

4. Appliquer la même procédure. Que peut-on conclure ?
5. Proposer une méthode pour calculer la VaR à partir des rendements haute fréquence.

Une analyse exploratoire des données réelles précède l'ajustement.

## Notebooks

- [Simulation](notebooks/01_simulation.ipynb)
- [Données réelles](notebooks/02_donnees_reelles.ipynb)
- [GARCH sur le Bitcoin](notebooks/03_garch_donnees_reelles.ipynb)
- [VaR](notebooks/04_var.ipynb)
