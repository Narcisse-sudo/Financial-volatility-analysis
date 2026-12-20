"""Modèle GARCH(1,1) : log-vraisemblance (loi normale ou Student), estimation,
écarts-types robustes et prévision de la variance à un jour.

Modèle GARCH(1,1) gaussien :
    X_t = mu + eps_t,   eps_t = sigma_t Z_t,   Z_t i.i.d. N(0, 1)
    sigma_t^2 = omega + alpha eps_{t-1}^2 + beta sigma_{t-1}^2
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln
from scipy.stats import norm


def garch_variance(eps: np.ndarray, omega: float, alpha: float, beta: float,
                   sigma2_init: float) -> np.ndarray:
    """Variance conditionnelle sigma_t^2 par récurrence, à partir de sigma_1^2 = sigma2_init.

    Renvoie un tableau de longueur n + 1 : sigma2[t] pour t = 1..n, et
    sigma2[n] = prévision à l'horizon 1 pour le jour n + 1.
    """
    n = len(eps)
    sigma2 = np.empty(n + 1)
    sigma2[0] = sigma2_init
    for t in range(1, n + 1):
        sigma2[t] = omega + alpha * eps[t - 1] ** 2 + beta * sigma2[t - 1]
    return sigma2


def loglik_t(params: np.ndarray, x: np.ndarray, sigma2_init: float) -> np.ndarray:
    """Contributions l_t(theta) à la log-vraisemblance conditionnelle.

    - 4 paramètres (mu, omega, alpha, beta) : Z_t ~ N(0, 1)
        l_t = -1/2 [ log(2 pi) + log sigma_t^2 + eps_t^2 / sigma_t^2 ]
    - 5 paramètres (mu, omega, alpha, beta, nu) : Z_t ~ Student standardisée
      (variance 1, nu > 2), de densité
        f(z) = Gamma((nu+1)/2) / [Gamma(nu/2) sqrt(pi (nu-2))] (1 + z^2/(nu-2))^(-(nu+1)/2)
      et l_t = log f(eps_t / sigma_t) - 1/2 log sigma_t^2.
    """
    mu, omega, alpha, beta = params[:4]
    eps = x - mu
    sigma2 = garch_variance(eps, omega, alpha, beta, sigma2_init)[:-1]
    if len(params) == 4:
        return -0.5 * (np.log(2 * np.pi) + np.log(sigma2) + eps**2 / sigma2)

    nu = params[4]
    const = gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(np.pi * (nu - 2))
    return (const - 0.5 * np.log(sigma2)
            - (nu + 1) / 2 * np.log1p(eps**2 / (sigma2 * (nu - 2))))


def _gradients_t(params: np.ndarray, x: np.ndarray, sigma2_init: float) -> np.ndarray:
    """Gradient numérique de chaque l_t (matrice n x k), différences centrées."""
    k = len(params)
    g = np.empty((len(x), k))
    for j in range(k):
        h = 1e-5 * max(abs(params[j]), 1e-4)
        e = np.zeros(k)
        e[j] = h
        g[:, j] = (loglik_t(params + e, x, sigma2_init) - loglik_t(params - e, x, sigma2_init)) / (2 * h)
    return g


def _hessienne(params: np.ndarray, x: np.ndarray, sigma2_init: float) -> np.ndarray:
    """Hessienne numérique de la log-vraisemblance totale (somme des l_t)."""
    k = len(params)
    H = np.empty((k, k))
    for j in range(k):
        h = 1e-5 * max(abs(params[j]), 1e-4)
        e = np.zeros(k)
        e[j] = h
        gp = _gradients_t(params + e, x, sigma2_init).sum(axis=0)
        gm = _gradients_t(params - e, x, sigma2_init).sum(axis=0)
        H[:, j] = (gp - gm) / (2 * h)
    return (H + H.T) / 2


def ajuste_garch(x: pd.Series | np.ndarray, dist: str = "normal") -> dict:
    """Estime un GARCH(1,1) par maximum de (quasi-)vraisemblance conditionnel.

    dist = "normal" : Z_t ~ N(0, 1) ; dist = "t" : Z_t ~ Student standardisée,
    le degré de liberté nu > 2 est estimé avec les autres paramètres.

    - sigma_1^2 est fixée à la variance empirique de x ;
    - contraintes : omega > 0, alpha >= 0, beta >= 0, alpha + beta < 1 ;
    - écarts-types : V = I^{-1} J I^{-1} (« sandwich », robuste si Z_t n'est pas
      gaussien), avec I = - hessienne et J = somme des produits des gradients.

    Parameters
    ----------
    x : rendements (de préférence en %, pour la stabilité numérique).

    Returns
    -------
    dict
        params, se (sandwich), se_mv (inverse de l'information), loglik, aic, bic,
        sigma2 (n + 1 valeurs, la dernière = prévision du jour n + 1), z (résidus
        standardisés), index.
    """
    index = x.index if isinstance(x, pd.Series) else None
    x = np.asarray(x, dtype=float)
    n = len(x)
    sigma2_init = x.var()

    def objectif(p):
        return -loglik_t(p, x, sigma2_init).sum()

    depart = np.array([x.mean(), 0.05 * x.var(), 0.08, 0.90])
    bornes = [(None, None), (1e-8, None), (0.0, 1.0), (0.0, 1.0)]
    noms = ["mu", "omega", "alpha", "beta"]
    if dist == "t":
        depart = np.append(depart, 8.0)
        bornes.append((2.05, 200.0))
        noms.append("nu")
    contrainte = {"type": "ineq", "fun": lambda p: 0.9999 - p[2] - p[3]}
    res = minimize(objectif, depart, method="SLSQP", bounds=bornes,
                   constraints=[contrainte], options={"ftol": 1e-10, "maxiter": 500})
    params = res.x

    # Variance asymptotique sandwich
    I = -_hessienne(params, x, sigma2_init)
    g = _gradients_t(params, x, sigma2_init)
    J = g.T @ g
    I_inv = np.linalg.inv(I)
    V = I_inv @ J @ I_inv

    mu, omega, alpha, beta = params[:4]
    eps = x - mu
    sigma2 = garch_variance(eps, omega, alpha, beta, sigma2_init)
    loglik = -res.fun
    k = len(params)

    return {
        "params": pd.Series(params, index=noms),
        "se": pd.Series(np.sqrt(np.diag(V)), index=noms),
        "se_mv": pd.Series(np.sqrt(np.diag(I_inv)), index=noms),
        "loglik": loglik,
        "aic": -2 * loglik + 2 * k,
        "bic": -2 * loglik + k * np.log(n),
        "n": n,
        "dist": dist,
        "sigma2_init": sigma2_init,
        "converge": res.success,
        "sigma2": sigma2,
        "z": eps / np.sqrt(sigma2[:-1]),
        "index": index,
    }


def tableau_garch(fit: dict) -> pd.DataFrame:
    """Tableau des paramètres : estimation, écart-type robuste, t de Student, p-valeur."""
    p, se = fit["params"], fit["se"]
    t = p / se
    return pd.DataFrame({
        "estimation": p,
        "écart-type": se,
        "t": t,
        "p-valeur": 2 * norm.sf(np.abs(t)),
    })


def variance_filtree(fit: dict, x: pd.Series) -> pd.Series:
    """Applique le GARCH estimé (paramètres FIXES) à une série plus longue x
    (période d'estimation + période de test).

    sigma_t^2 = omega + alpha eps_{t-1}^2 + beta sigma_{t-1}^2 n'utilise que
    l'information jusqu'en t - 1 : sur la période de test, c'est la prévision
    à l'horizon 1 faite la veille, sans utiliser les données futures.

    x doit commencer à la même date que l'échantillon d'estimation (même
    valeur initiale sigma_1^2).
    """
    mu, omega, alpha, beta = fit["params"].iloc[:4]
    eps = np.asarray(x, dtype=float) - mu
    sigma2 = garch_variance(eps, omega, alpha, beta, fit["sigma2_init"])[:-1]
    return pd.Series(sigma2, index=x.index)
