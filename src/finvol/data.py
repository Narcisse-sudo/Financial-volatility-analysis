"""Téléchargement et chargement des prix (Yahoo Finance et Binance)."""

from io import BytesIO
from pathlib import Path
from urllib.request import urlopen

import pandas as pd
import yfinance as yf


ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"


def download_prices(tickers: dict[str, str], start: str, end: str, filename: str) -> pd.DataFrame:
    """Télécharge les prix de clôture ajustés et les enregistre en CSV.

    Parameters
    ----------
    tickers : dict
        Correspondance {nom de colonne: ticker Yahoo},
        par ex. {"CAC40": "^FCHI", "Nikkei225": "^N225"}.
    start, end : str
        Dates au format "AAAA-MM-JJ". Attention : `end` est EXCLUE par
        yfinance ; pour inclure le 31/12/2024, passer end="2025-01-01".
    filename : str
        Nom du fichier CSV écrit dans data/raw/.

    Returns
    -------
    pd.DataFrame
        Index = dates, une colonne par indice. Les jours fériés propres à
        chaque marché restent en NaN ; ils sont traités dans les notebooks.
    """
    raw = yf.download(list(tickers.values()), start=start, end=end, auto_adjust=True)
    if raw is None or raw.empty:
        raise ValueError(f"Aucune donnée reçue pour {list(tickers.values())}")

    # yfinance renvoie des colonnes MultiIndex
    prices = raw["Close"]
    if isinstance(prices, pd.Series):
        prices = prices.to_frame(name=list(tickers.values())[0])

    # Colonnes renommées avec des noms
    prices = prices[list(tickers.values())]
    prices.columns = list(tickers.keys())
    prices.index.name = "Date"

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    prices.to_csv(RAW_DIR / filename)
    return prices


def load_prices(filename: str) -> pd.DataFrame:
    """Charge un CSV de prix déjà téléchargé depuis data/raw/."""
    return pd.read_csv(RAW_DIR / filename, index_col="Date", parse_dates=True)


def download_bitcoin(debut: str, fin: str, filename: str) -> pd.Series:
    """Télécharge les prix du Bitcoin (BTC/USDT) toutes les 5 minutes.

    Source : archives publiques de Binance, un fichier zip par mois.

    Parameters
    ----------
    debut, fin : str
        Premier et dernier mois, au format "AAAA-MM" (tous deux inclus,
        jusqu'à 2024-12 : le format des dates change en 2025).
    filename : str
        Nom du fichier CSV compressé écrit dans data/raw/.

    Returns
    -------
    pd.Series
        Prix de clôture de chaque intervalle de 5 minutes. La date est celle
        du début de l'intervalle, en temps universel (UTC). Les prix absents
        (pannes de la plateforme) sont laissés en NaN.
    """
    url = "https://data.binance.vision/data/spot/monthly/klines/BTCUSDT/5m"
    morceaux = []
    for mois in pd.period_range(debut, fin, freq="M"):
        with urlopen(f"{url}/BTCUSDT-5m-{mois}.zip", timeout=60) as reponse:
            contenu = BytesIO(reponse.read())
        # Colonne 0 : début de l'intervalle (en millisecondes) ; colonne 4 : clôture
        morceaux.append(pd.read_csv(contenu, compression="zip", header=None,
                                    usecols=[0, 4], names=["Date", "BTC"]))

    prix = pd.concat(morceaux)
    prix["Date"] = pd.to_datetime(prix["Date"], unit="ms")
    prix = prix.set_index("Date")["BTC"]
    # Grille régulière de 5 minutes ; les pannes de la plateforme deviennent des NaN
    prix.index = prix.index.floor("5min")
    prix = prix.asfreq("5min")

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    prix.to_csv(RAW_DIR / filename)
    return prix
