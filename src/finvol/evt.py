"""Théorie des valeurs extrêmes : estimateur de Hill, POT / loi GPD, choix du seuil.

Toutes les fonctions travaillent sur les PERTES y = -r (valeurs positives
dans la queue).
"""
import numpy as np
import pandas as pd
from scipy.stats import genpareto


def exces_moyen(y: pd.Series | np.ndarray, seuils: np.ndarray) -> pd.DataFrame:
    """Fonction des excès moyens e(u) = E[Y - u | Y > u].

    Si la GPD est valide au-delà de u0, e(u) est une droite de pente
    xi / (1 - xi) pour u > u0.

    Returns
    -------
    pd.DataFrame
        Index = seuil u ; colonnes : excès moyen, n_u, demi-largeur de l'IC à 95 %.
    """
    y = np.asarray(y, dtype=float)
    lignes = {}
    for u in seuils:
        exces = y[y > u] - u
        n_u = len(exces)
        if n_u < 2:
            continue
        lignes[u] = {
            "excès moyen": exces.mean(),
            "n_u": n_u,
            "ic95": 1.96 * exces.std(ddof=1) / np.sqrt(n_u),
        }
    return pd.DataFrame(lignes).T.rename_axis("u")


def hill(y: pd.Series | np.ndarray, u: float) -> dict:
    """Estimateur de Hill de l'indice de queue gamma (EMV du modèle de Pareto).

    gamma_hat = [ (1/n_u) * sum_{Y_i > u} log(Y_i / u) ]^(-1),   u > 0.

    Returns
    -------
    dict
        u, n_u, gamma, écart-type asymptotique gamma / sqrt(n_u).
    """
    y = np.asarray(y, dtype=float)
    queue = y[y > u]
    n_u = len(queue)
    gamma = 1 / np.mean(np.log(queue / u))
    return {"u": u, "n": len(y), "n_u": n_u, "gamma": gamma, "se": gamma / np.sqrt(n_u)}


def var_es_hill(fit: dict, alpha: float) -> tuple[float, float]:
    """VaR et ES de la PERTE avec le modèle de Pareto (estimateur de Hill) :

        VaR(alpha) = u * (n_u / (n * alpha))^(1/gamma)
        ES(alpha)  = VaR(alpha) * gamma / (gamma - 1)      (gamma > 1)

    Valable pour alpha < n_u / n.
    """
    u, n, n_u, g = fit["u"], fit["n"], fit["n_u"], fit["gamma"]
    var = u * (n_u / (n * alpha)) ** (1 / g)
    es = var * g / (g - 1) if g > 1 else np.inf
    return var, es


def var_es_gpd(fit: dict, alpha: float) -> tuple[float, float]:
    """VaR et ES de la PERTE avec la GPD au-delà du seuil u :

        VaR(alpha) = u + sigma_u / xi * [ (n * alpha / n_u)^(-xi) - 1 ]
        ES(alpha)  = VaR(alpha) + (sigma_u + xi * (VaR(alpha) - u)) / (1 - xi)   (xi < 1)

    Valable pour alpha < n_u / n.
    """
    u, n, n_u = fit["u"], fit["n"], fit["n_u"]
    xi, sigma = fit["xi"], fit["sigma_u"]
    var = u + sigma / xi * ((n * alpha / n_u) ** (-xi) - 1)
    es = var + (sigma + xi * (var - u)) / (1 - xi) if xi < 1 else np.inf
    return var, es


def hill_par_k(y: pd.Series | np.ndarray, ks: np.ndarray) -> pd.DataFrame:
    """Graphique de Hill : gamma_hat en fonction du nombre k de plus grandes
    pertes retenues (le seuil est alors la (k+1)-ième plus grande perte)."""
    y_tri = np.sort(np.asarray(y, dtype=float))[::-1]
    lignes = {}
    for k in ks:
        u = y_tri[k]  # (k+1)-ième plus grande perte
        lignes[k] = hill(y, u)
    return pd.DataFrame(lignes).T.rename_axis("k")


def ajuste_gpd(y: pd.Series | np.ndarray, u: float) -> dict:
    """Ajuste une GPD(sigma_u, xi) aux dépassements Y - u | Y > u par EMV.

    Écarts-types asymptotiques (valables si xi > -1/2), inverse de
    l'information de Fisher de la GPD :
        var(sigma) = 2 sigma^2 (1 + xi) / n_u
        var(xi)    = (1 + xi)^2 / n_u
        cov        = sigma (1 + xi) / n_u
    et, par la méthode delta, pour sigma* = sigma - xi u :
        var(sigma*) = var(sigma) + u^2 var(xi) - 2 u cov.

    Returns
    -------
    dict
        u, n, n_u, xi, sigma_u, sigma* = sigma_u - xi * u, et leurs écarts-types.
    """
    y = np.asarray(y, dtype=float)
    exces = y[y > u] - u
    n_u = len(exces)
    xi, _, sigma = genpareto.fit(exces, floc=0)

    var_sigma = 2 * sigma**2 * (1 + xi) / n_u
    var_xi = (1 + xi) ** 2 / n_u
    cov = sigma * (1 + xi) / n_u
    var_sigma_mod = var_sigma + u**2 * var_xi - 2 * u * cov

    return {
        "u": u,
        "n": len(y),
        "n_u": n_u,
        "xi": xi,
        "se xi": np.sqrt(var_xi),
        "sigma_u": sigma,
        "se sigma_u": np.sqrt(var_sigma),
        "sigma*": sigma - xi * u,
        "se sigma*": np.sqrt(var_sigma_mod),
        "cov sigma_u,xi": cov,
    }


def niveau_retour(fit: dict, m: np.ndarray) -> np.ndarray:
    """Niveau de retour x_m de la perte pour une période de retour de m jours
    (perte dépassée en moyenne une fois tous les m jours) :

        x_m = u + sigma_u / xi * [ (m * zeta_u)^xi - 1 ],   zeta_u = n_u / n.
    """
    m = np.asarray(m, dtype=float)
    zeta = fit["n_u"] / fit["n"]
    return fit["u"] + fit["sigma_u"] / fit["xi"] * ((m * zeta) ** fit["xi"] - 1)


def niveau_retour_se(fit: dict, m: np.ndarray, h: float = 1e-6) -> np.ndarray:
    """Écart-type de x_m par la méthode delta, avec (zeta_u, sigma_u, xi) :
    var(zeta_u) = zeta_u (1 - zeta_u) / n, indépendant de (sigma_u, xi)."""
    zeta = fit["n_u"] / fit["n"]
    theta = np.array([zeta, fit["sigma_u"], fit["xi"]])
    V = np.zeros((3, 3))
    V[0, 0] = zeta * (1 - zeta) / fit["n"]
    V[1, 1] = fit["se sigma_u"] ** 2
    V[2, 2] = fit["se xi"] ** 2
    V[1, 2] = V[2, 1] = fit["cov sigma_u,xi"]

    def x(t):
        z, s, xi = t
        return fit["u"] + s / xi * ((np.asarray(m, dtype=float) * z) ** xi - 1)

    # gradient numérique (différences centrées)
    grad = []
    for j in range(3):
        e = np.zeros(3)
        e[j] = h * max(abs(theta[j]), 1e-8)
        grad.append((x(theta + e) - x(theta - e)) / (2 * e[j]))
    grad = np.array(grad)  # 3 x len(m)
    return np.sqrt(np.einsum("im,ij,jm->m", grad, V, grad))


def stabilite_gpd(y: pd.Series | np.ndarray, seuils: np.ndarray) -> pd.DataFrame:
    """Ajuste la GPD pour plusieurs seuils : xi et sigma* doivent rester
    à peu près constants au-delà d'un bon seuil."""
    return pd.DataFrame([ajuste_gpd(y, u) for u in seuils]).set_index("u")
