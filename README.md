# Analyse de la volatilité financière

![Volatilité du CAC 40 et du Nikkei 225, VaR du S&P 500 et rendements du Bitcoin toutes les 5 minutes](images/banniere.png)

Projet d'économétrie financière du M2 DS (cours de J. Park, 2026-2027), réalisé par Narcisse Dalko.

La volatilité mesure la taille des variations d'un prix. Le projet l'étudie en trois temps : la comparer entre deux périodes et deux pays, s'en servir pour prévoir les pertes, puis la modéliser avec des prix relevés toutes les 5 minutes.

## Les trois sujets

### Sujet 1 : effet de la pandémie sur la volatilité

Données : CAC 40 et Nikkei 225, prix journaliers de 2015 à 2024.

La volatilité monte après 2020, mais la hausse n'est pas significative à 5 % quand on tient compte de l'autocorrélation des rendements au carré ($p = 0{,}11$ pour le CAC 40, $0{,}27$ pour le Nikkei). Le Nikkei est plus volatil que le CAC 40 sur 2015-2019 ($p = 0{,}002$). Sur 2020-2024, on ne détecte plus de différence.

[Questions](sujet_1/README.md) · [Analyse exploratoire](sujet_1/notebooks/01_analyse_exploratoire.ipynb) · [Réponses aux questions](sujet_1/notebooks/02_reponses_questions.ipynb)

### Sujet 2 : volatilité et gestion du risque (option 1)

Données : S&P 500, prix journaliers de 2005 à 2024. Les modèles sont estimés sur 2005-2019 et testés sur 2020-2024.

Le GARCH prévoit mieux la volatilité qu'une valeur constante (erreur quadratique réduite de 29 %). Pour la VaR à 1 %, la théorie des valeurs extrêmes a un nombre correct de dépassements (16 pour 12,6 attendus), mais ils sont groupés pendant les crises. Le GARCH suit les crises, mais ses dépassements sont trop nombreux (22 avec une loi de Student).

[Questions](sujet_2/README.md) · [Analyse exploratoire](sujet_2/notebooks/01_analyse_exploratoire.ipynb) · [Question (a)](sujet_2/notebooks/02_question_a.ipynb) · [Questions (b) et (c)](sujet_2/notebooks/03_question_b_c.ipynb)

### Sujet 3 : GARCH et volatilité stochastique à haute fréquence (option 2)

Données : simulations, puis Bitcoin toutes les 5 minutes de 2018 à 2024.

Sur les données simulées, les paramètres du GARCH se rapprochent des vraies valeurs quand la fréquence augmente, comme le prévoit la théorie. Sur le Bitcoin, ils ne se stabilisent pas. La VaR journalière proposée utilise un GARCH sur des rendements de 30 minutes. Elle est acceptée à 1 %, et trop prudente à 5 %.

[Questions](sujet_3/README.md) · [Simulation](sujet_3/notebooks/01_simulation.ipynb) · [Données réelles](sujet_3/notebooks/02_donnees_reelles.ipynb) · [GARCH sur le Bitcoin](sujet_3/notebooks/03_garch_donnees_reelles.ipynb) · [VaR](sujet_3/notebooks/04_var.ipynb)

## Compétences acquises

En statistique, le projet m'a appris à :

- tester l'égalité de deux moyennes sur des données autocorrélées, avec une variance de long terme ;
- ajuster une loi de Pareto généralisée aux pertes extrêmes et choisir son seuil ;
- estimer un GARCH par maximum de vraisemblance et vérifier ses résidus ;
- simuler un modèle en temps continu avec le schéma d'Euler ;
- calculer une VaR et la tester sur une période que le modèle n'a pas vue.

En programmation, il m'a appris à :

- écrire un package Python réutilisé par tous les notebooks ;
- contrôler mon propre code en le comparant au package `arch` ;
- traiter plus de 700 000 prix à haute fréquence, avec des données manquantes ;
- rendre un projet reproductible avec `uv` et Git.

## Organisation du dépôt

```text
src/finvol/     fonctions communes aux trois sujets
  data.py         téléchargement et chargement des prix
  eda.py          statistiques descriptives, test de Ljung-Box
  hypothesis.py   tests d'égalité de moyennes (sujet 1)
  evt.py          théorie des valeurs extrêmes (sujet 2)
  garch.py        modèle GARCH(1,1) (sujet 2)
  risk.py         tests de la VaR et des prévisions (sujets 2 et 3)
  highfreq.py     simulation et GARCH à haute fréquence (sujet 3)
sujet_1/        questions, notebooks et figures
sujet_2/        questions, notebooks et figures
sujet_3/        questions, notebooks et figures
data/raw/       prix téléchargés
journal/        avancement du projet
```

## Lancer le projet

Le projet utilise Python 3.13 et [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Narcisse-sudo/Financial-volatility-analysis.git
cd Financial-volatility-analysis
uv sync
```

Dans VS Code, choisir ensuite l'interpréteur `.venv` pour ouvrir les notebooks.

Les prix journaliers sont dans le dépôt. Ceux du Bitcoin n'y sont pas : pour les télécharger, mettre `download = True` dans le notebook `sujet_3/notebooks/02_donnees_reelles.ipynb` (environ 2 minutes).
