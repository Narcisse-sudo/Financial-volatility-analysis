"""Analyse exploratoire : statistiques descriptives et test de Ljung-Box."""

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox

JOURS_PAR_AN = 252  # sans compter les week-ends et jours fériés


def stats_descriptives(r: pd.Series) -> dict:
    """Statistiques descriptives d'une série de log-rendements journaliers.

    - variance        : sigma^2 = (1/T) sum R_t^2 - Rbar^2
    - volatilité      : sigma_jour = racine de la variance
    - vol. annualisée : sigma_an = sqrt(T) * sigma_jour
    - skewness / kurtosis empiriques
    - Jarque-Bera : JB = n (Skew^2/6 + (Kurt-3)^2/24) ~ chi2(2)

    Parameters
    ----------
    r : pd.Series
        Log-rendements journaliers.

    Returns
    -------
    dict
        Une entrée par statistique ; à assembler en DataFrame.
    """
    r = r.dropna()
    n = len(r)
    moyenne = r.mean()
    moy_r2 = (r**2).mean()
    variance = moy_r2 - moyenne**2
    vol_jour = np.sqrt(variance)
    jb = stats.jarque_bera(r)

    return {
        "n": n,
        "moyenne": moyenne,
        "moyenne R²": moy_r2,
        "vol. journalière": vol_jour,
        "vol. annualisée": np.sqrt(JOURS_PAR_AN) * vol_jour,
        "skewness": stats.skew(r),
        "kurtosis": stats.kurtosis(r, fisher=False),
        "JB": jb.statistic,
        "JB p-valeur": jb.pvalue,
    }


def tableau_descriptif(series: dict[str, pd.Series]) -> pd.DataFrame:
    """Applique `stats_descriptives` à plusieurs séries.

    Parameters
    ----------
    series : dict
        {nom de la ligne: série de log-rendements}.

    Returns
    -------
    pd.DataFrame
        Une ligne par série, une colonne par statistique.
    """
    return pd.DataFrame({nom: stats_descriptives(r) for nom, r in series.items()}).T


def tableau_ljung_box(
    series: dict[str, pd.Series], lags: list[int] = [5, 10, 20]
) -> pd.DataFrame:
    """Test de Ljung-Box sur R_t et sur R_t^2 pour plusieurs séries.

    Parameters
    ----------
    series : dict
        {nom de la série: log-rendements}.
    lags : list of int
        Valeurs de K testées.

    Returns
    -------
    pd.DataFrame
        Index (série, variable) avec variable dans {"R", "R²"} ;
        colonnes (Q, p-valeur) pour chaque K.
    """
    lignes = {}
    for nom, r in series.items():
        r = r.dropna()
        for variable, x in [("R", r), ("R²", r**2)]:
            lb = acorr_ljungbox(x, lags=lags)
            ligne = {}
            for k in lags:
                ligne[(f"K={k}", "Q")] = lb.loc[k, "lb_stat"]
                ligne[(f"K={k}", "p-valeur")] = lb.loc[k, "lb_pvalue"]
            lignes[(nom, variable)] = ligne
    return pd.DataFrame(lignes).T
