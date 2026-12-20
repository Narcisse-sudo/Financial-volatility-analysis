"""Haute fréquence : simulation d'un modèle à volatilité stochastique, ajustement
du GARCH(1,1) à plusieurs fréquences et prévision de la variance journalière.
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import lfilter


def simuler_vs(omega0, alpha0, beta0, n_jours, n_pas, graine):
    """Simule le log-prix X et la variance sigma2 par le schéma d'Euler.

    L'unité de temps est le jour, avec n_pas pas par jour.
    """
    delta = 1 / n_pas
    N = n_jours * n_pas

    rng = np.random.default_rng(graine)
    Z1 = rng.standard_normal(N)
    Z2 = rng.standard_normal(N)

    X = np.zeros(N + 1)
    sigma2 = np.zeros(N + 1)
    sigma2[0] = omega0 / beta0

    for i in range(N):
        X[i + 1] = X[i] + np.sqrt(sigma2[i] * delta) * Z1[i]
        sigma2[i + 1] = (
            sigma2[i]
            + (omega0 - beta0 * sigma2[i]) * delta
            + np.sqrt(2 * delta) * alpha0 * sigma2[i] * Z2[i]
        )

    return X, sigma2


def ajuste_garch_hf(r, m):
    """Ajuste un GARCH(1,1) gaussien sans moyenne, avec m rendements par jour.

    r contient les rendements multipliés par sqrt(m). Renvoie les paramètres
    remis à l'échelle : m*omega, sqrt(m)*alpha et m*(1 - alpha - beta).

    La recherche porte sur le logarithme des paramètres : ils restent positifs
    et on peut passer d'un ordre de grandeur à un autre.
    """
    r2 = np.asarray(r) ** 2
    variance = r2.mean()

    def objectif(log_p):
        p = np.exp(log_p)
        omega = p[0] / m
        alpha = p[1] / np.sqrt(m)
        beta = 1 - alpha - p[2] / m
        if beta < 0:
            return 1e10
        # sigma2[t] = omega + alpha * r2[t-1] + beta * sigma2[t-1]
        entree = np.concatenate([[variance], omega + alpha * r2[:-1]])
        sigma2 = lfilter([1], [1, -beta], entree)
        return 0.5 * np.sum(np.log(sigma2) + r2 / sigma2)

    depart = np.log([0.05 * variance, 0.08, 0.05])
    res = minimize(
        objectif,
        x0=depart,
        method="Nelder-Mead",
        options={
            "initial_simplex": np.vstack([depart, depart + 0.7 * np.eye(3)]),
            "xatol": 1e-5, "fatol": 1e-5, "maxiter": 2000,
        },
    )
    if not res.success:
        raise RuntimeError(res.message)
    return pd.Series(np.exp(res.x), index=["omega", "alpha", "beta"])


def prevision_variance_jour(r, params, m, variance_init):
    """Prévoit la variance de chaque journée à partir de m rendements par jour.

    La prévision du jour est faite à la fin de la veille. Elle fait la moyenne
    des prévisions GARCH des m pas de la journée :
        E[sigma2 au pas h] = omega + (alpha + beta) * E[sigma2 au pas h - 1].

    Parameters
    ----------
    r : rendements multipliés par sqrt(m), comme dans ajuste_garch_hf.
    params : résultat de ajuste_garch_hf (paramètres remis à l'échelle).
    variance_init : variance utilisée pour le tout premier pas.

    Returns
    -------
    np.ndarray
        Une variance prévue par journée (même unité que le rendement journalier au carré).
    """
    r2 = np.asarray(r) ** 2
    omega = params["omega"] / m
    alpha = params["alpha"] / np.sqrt(m)
    somme = 1 - params["beta"] / m  # alpha + beta du GARCH
    entree = np.concatenate([[variance_init], omega + alpha * r2[:-1]])
    sigma2 = lfilter([1], [1, -(somme - alpha)], entree)

    prevision = sigma2[::m].copy()  # premier pas de chaque journée, connu la veille
    total = prevision.copy()
    for _ in range(m - 1):
        prevision = omega + somme * prevision
        total += prevision
    return total / m
