"""Tests d'égalité de moyennes pour des données corrélées."""

import numpy as np
import pandas as pd
from scipy.stats import norm


def autocovariance(x: np.ndarray, j: int) -> float:
    """Autocovariance empirique au décalage j.

    gamma_hat(j) = (1/n) * sum_{t=1}^{n-j} (x_t - xbar)(x_{t+j} - xbar)
    avec une division par n.
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    xc = x - x.mean()
    return np.sum(xc[: n - j] * xc[j:]) / n


def variance_long_terme(x: pd.Series | np.ndarray, q: int) -> float:
    """Variance de long terme, avec le noyau de Bartlett :

        v = gamma(0) + 2 * sum_{j=1}^{q} (1 - j / (q + 1)) * gamma(j)

    Parameters
    ----------
    x : série (ici R_t^2), sans NaN.
    q : fenêtre (nombre de décalages pris en compte)

    Returns
    -------
    float
        Estimation de v
    """
    x = np.asarray(x, dtype=float)
    if q < 0 or q >= len(x):
        raise ValueError("q doit vérifier 0 <= q < n")

    v = autocovariance(x, 0)
    for j in range(1, q + 1):
        w = 1 - j / (q + 1)
        v += 2 * w * autocovariance(x, j)
    return v


def test_egalite_moyennes(
    x: pd.Series | np.ndarray, y: pd.Series | np.ndarray, q: int
) -> dict:
    """Test de H0 : E[X] = E[Y] pour deux échantillons indépendants entre eux.

    q = 0  -> v = variance empirique : test i.i.d. habituel ;
    q > 0  -> v = variance de long terme : test corrigé de l'autocorrélation.

    Parameters
    ----------
    x, y : échantillons (ici R_t^2 sur chaque période), sans NaN.
    q : fenêtre utilisée pour les deux variances de long terme.

    Returns
    -------
    dict
        n1, n2, moyennes, variances de long terme, T et p-valeur.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n1, n2 = len(x), len(y)
    v1 = variance_long_terme(x, q)
    v2 = variance_long_terme(y, q)

    T = (x.mean() - y.mean()) / np.sqrt(v1 / n1 + v2 / n2)
    p = 2 * norm.sf(abs(T))  # sf = 1 - cdf, plus précis pour les petites p-valeurs

    return {
        "q": q,
        "n1": n1,
        "n2": n2,
        "moyenne 1": x.mean(),
        "moyenne 2": y.mean(),
        "v1": v1,
        "v2": v2,
        "T": T,
        "p-valeur": p,
    }


def test_moyenne_nulle(d: pd.Series | np.ndarray, q: int) -> dict:
    """Test de H0 : E[D] = 0 pour une série éventuellement autocorrélée.

    Sert au test apparié : D_t = X_t - Y_t, avec X et Y observés aux mêmes
    dates.


    Parameters
    ----------
    d : série des différences, sans NaN.
    q : fenêtre de la variance de long terme (q = 0 : test i.i.d.).

    Returns
    -------
    dict
        n, moyenne, variance de long terme, T et p-valeur.
    """
    d = np.asarray(d, dtype=float)
    n = len(d)
    v = variance_long_terme(d, q)

    T = d.mean() / np.sqrt(v / n)
    p = 2 * norm.sf(abs(T))

    return {
        "q": q,
        "n": n,
        "moyenne D": d.mean(),
        "v_D": v,
        "T": T,
        "p-valeur": p,
    }
