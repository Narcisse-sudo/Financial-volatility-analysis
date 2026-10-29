"""Tests d'égalité de moyennes pour des données corrélées (sujet 1).

Volatilité = moyenne des rendements au carré ; la variance de la moyenne est
remplacée par une variance de long terme (Newey-West / HAC) pour tenir compte
de l'autocorrélation des rendements au carré. Calcul des p-valeurs.
"""
