# Sujet 1 : effet de la pandémie sur la volatilité

Ce sujet étudie l'effet de la pandémie de COVID sur la volatilité de deux marchés, le CAC 40 et le Nikkei 225, à partir des prix journaliers de 2015 à 2024.

## Questions

1. La volatilité est-elle différente entre 2015-2019 et 2020-2024 ?
2. Est-elle différente entre les deux pays sur une même période ?

Chaque question est posée comme l'égalité des moyennes de deux séries de rendements au carré. Ces rendements au carré sont corrélés dans le temps, donc le test usuel pour deux suites i.i.d. ne convient pas : on corrige sa variance, puis on calcule la $p$-valeur.

Une analyse exploratoire des données précède les tests.

## Notebooks

- [Analyse exploratoire](notebooks/01_analyse_exploratoire.ipynb)
- [Réponses aux questions](notebooks/02_reponses_questions.ipynb)
