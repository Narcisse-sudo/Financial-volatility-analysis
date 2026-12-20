"""Backtesting de la VaR (tests de Kupiec et de Christoffersen) et évaluation
des prévisions de volatilité (MSE, QLIKE, régression de Mincer-Zarnowitz).
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import chi2


def _xlogy(x: float, y: float) -> float:
    """x * log(y) avec la convention 0 * log(0) = 0."""
    return 0.0 if x == 0 else x * np.log(y)


def backtest_var(pertes: pd.Series, var: pd.Series, alpha: float) -> dict:
    """Backtesting d'une VaR de niveau alpha (VaR exprimée en PERTE).

    Dépassement le jour t : I_t = 1 si perte_t > VaR_t.

    - Kupiec (couverture inconditionnelle) : H0 : P(I_t = 1) = alpha
        LR_uc = -2 [ log L(alpha) - log L(pi_hat) ] ~ chi2(1),  pi_hat = x / n
    - Christoffersen (indépendance) : H0 : P(I_t = 1 | I_{t-1} = 1) = P(I_t = 1 | I_{t-1} = 0)
        LR_ind = -2 [ log L(pi) - log L(pi_01, pi_11) ] ~ chi2(1)
      où pi_ij = P(I_t = j | I_{t-1} = i) est estimé par n_ij / (n_i0 + n_i1).
    - Couverture conditionnelle : LR_cc = LR_uc + LR_ind ~ chi2(2).
    """
    I = (np.asarray(pertes, dtype=float) > np.asarray(var, dtype=float)).astype(int)
    n, x = len(I), int(I.sum())
    pi = x / n

    # Kupiec
    ll_0 = _xlogy(n - x, 1 - alpha) + _xlogy(x, alpha)
    ll_1 = _xlogy(n - x, 1 - pi) + _xlogy(x, pi)
    lr_uc = -2 * (ll_0 - ll_1)

    # Christoffersen : transitions entre jours consécutifs
    prec, suiv = I[:-1], I[1:]
    n00 = int(np.sum((prec == 0) & (suiv == 0)))
    n01 = int(np.sum((prec == 0) & (suiv == 1)))
    n10 = int(np.sum((prec == 1) & (suiv == 0)))
    n11 = int(np.sum((prec == 1) & (suiv == 1)))
    pi01 = n01 / (n00 + n01) if n00 + n01 > 0 else 0.0
    pi11 = n11 / (n10 + n11) if n10 + n11 > 0 else 0.0
    pi_c = (n01 + n11) / (n00 + n01 + n10 + n11)
    ll_ind_0 = _xlogy(n00 + n10, 1 - pi_c) + _xlogy(n01 + n11, pi_c)
    ll_ind_1 = (_xlogy(n00, 1 - pi01) + _xlogy(n01, pi01)
                + _xlogy(n10, 1 - pi11) + _xlogy(n11, pi11))
    lr_ind = -2 * (ll_ind_0 - ll_ind_1)
    lr_cc = lr_uc + lr_ind

    return {
        "n": n,
        "attendus": alpha * n,
        "dépassements": x,
        "taux (%)": 100 * pi,
        "dépassements consécutifs": n11,
        "LR Kupiec": lr_uc,
        "p Kupiec": chi2.sf(lr_uc, 1),
        "LR Christoffersen": lr_ind,
        "p Christoffersen": chi2.sf(lr_ind, 1),
        "LR cc": lr_cc,
        "p cc": chi2.sf(lr_cc, 2),
    }


def pertes_prevision(proxy: pd.Series, prev: pd.Series) -> dict:
    """Fonctions de perte entre une prévision de variance h_t et la variance
    « réalisée » approchée par le proxy r_t^2 :

        biais = moyenne de (r_t^2 - h_t)   (> 0 : la prévision sous-estime)
        MSE   = moyenne de (r_t^2 - h_t)^2
        QLIKE = moyenne de log h_t + r_t^2 / h_t

    Plus la perte est petite, meilleure est la prévision. La QLIKE est moins
    sensible aux quelques très grands r_t^2 que le MSE.
    """
    proxy, prev = np.asarray(proxy, dtype=float), np.asarray(prev, dtype=float)
    return {
        "biais moyen": np.mean(proxy - prev),
        "MSE": np.mean((proxy - prev) ** 2),
        "QLIKE": np.mean(np.log(prev) + proxy / prev),
    }


def mincer_zarnowitz(proxy: pd.Series, prev: pd.Series, maxlags: int = 10) -> dict:
    """Régression de Mincer-Zarnowitz : r_t^2 = a + b h_t + u_t.

    Une prévision sans biais vérifie a = 0 et b = 1. Les écarts-types sont
    de type HAC (Newey-West), car les u_t sont autocorrélés et hétéroscédastiques.
    Le R^2 mesure la part de la variabilité de r_t^2 expliquée par la prévision.

    Pour une prévision constante, la régression n'est pas définie (h_t est
    colinéaire à la constante) : on renvoie des valeurs manquantes et R^2 = 0.
    """
    prev = np.asarray(prev, dtype=float)
    if np.ptp(prev) == 0:
        return {"a": np.nan, "se a": np.nan, "b": np.nan, "se b": np.nan,
                "R²": 0.0, "Wald (a=0, b=1)": np.nan, "p-valeur": np.nan}

    X = sm.add_constant(prev)
    res = sm.OLS(np.asarray(proxy, dtype=float), X).fit(
        cov_type="HAC", cov_kwds={"maxlags": maxlags})
    test = res.wald_test((np.eye(2), np.array([0.0, 1.0])), scalar=True)
    return {
        "a": res.params[0],
        "se a": res.bse[0],
        "b": res.params[1],
        "se b": res.bse[1],
        "R²": res.rsquared,
        "Wald (a=0, b=1)": float(test.statistic),
        "p-valeur": float(test.pvalue),
    }
