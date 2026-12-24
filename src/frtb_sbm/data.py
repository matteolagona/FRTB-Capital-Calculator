from __future__ import annotations

import numpy as np
import pandas as pd
import yfinance as yf
from scipy.optimize import fsolve

from frtb_sbm.config import load_config, resolve_path

ECB = "https://data-api.ecb.europa.eu/service/data"
FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv"

YAHOO_PRICES = {
    "AAPL": "AAPL", "JPM": "JPM", "XOM": "XOM", "TSM": "TSM", "Siemens": "SIE.DE", "Enel": "ENEL.MI",
    "Euro Stoxx 50": "^STOXX50E", "WTI Jun. 2027": "CLM27.NYM", "WTI Dec. 2027": "CLZ27.NYM",
    "Brent Mar. 2027": "BZH27.NYM", "Gold Jun. 2027": "GCM27.CMX",
}
YAHOO_HISTORY = {
    "AAPL": "AAPL", "JPM": "JPM", "XOM": "XOM", "TSM": "TSM", "Siemens": "SIE.DE", "Enel": "ENEL.MI",
    "Euro Stoxx 50": "^STOXX50E", "Brent": "BZ=F", "Gold": "GC=F",
}
TREASURY_SERIES = {
    "DGS3MO": 0.25, "DGS6MO": 0.5, "DGS1": 1, "DGS2": 2, "DGS3": 3, "DGS5": 5, "DGS7": 7, "DGS10": 10, "DGS20": 20, "DGS30": 30,
}
SPREAD_SERIES = {"US corporate, A": "BAMLC0A3CA", "US corporate, BBB": "BAMLC0A4CBBB", "US corporate, BB": "BAMLH0A1HYBB"}


def svensson(maturity, beta0, beta1, beta2, beta3, tau1, tau2):
    x, y = np.asarray(maturity) / tau1, np.asarray(maturity) / tau2
    slope, second = (1 - np.exp(-x)) / x, (1 - np.exp(-y)) / y
    return beta0 + beta1 * slope + beta2 * (slope - np.exp(-x)) + beta3 * (second - np.exp(-y))


def _ecb(series: str, query: str) -> pd.DataFrame:
    table = pd.read_csv(f"{ECB}/{series}?{query}&format=csvdata")
    return table.assign(key=table["KEY"].str.split("."))


def _fred(series: str, date: str) -> float:
    table = pd.read_csv(f"{FRED}?id={series}&cosd={date}&coed={date}")
    return float(table[series].iloc[0])


def euro_curve(date: str, tenors: np.ndarray) -> np.ndarray:
    names = ["BETA0", "BETA1", "BETA2", "BETA3", "TAU1", "TAU2"]
    table = _ecb(f"YC/B.U2.EUR.4F.G_N_A.SV_C_YM.{'+'.join(names)}", f"startPeriod={date}&endPeriod={date}")
    parameters = table.set_index(table["key"].str[-1])["OBS_VALUE"]
    return svensson(tenors, *parameters[names]) / 100


def zero_from_par(tenors: np.ndarray, par_yields: np.ndarray) -> np.ndarray:
    def pricing_errors(zero: np.ndarray) -> np.ndarray:
        errors = []
        for tenor, par in zip(tenors, par_yields):
            # Up to six months the quoted yield is the one of a bill without coupons
            times = np.arange(0.5, tenor + 0.25, 0.5) if tenor > 0.5 else np.array([tenor])
            discounts = np.exp(-np.interp(times, tenors, zero) * times)
            coupon = par / 2 if tenor > 0.5 else (1 + par / 2) ** (2 * tenor) - 1
            errors.append(coupon * discounts.sum() + discounts[-1] - 1)
        return np.array(errors)

    return fsolve(pricing_errors, par_yields, xtol=1e-12)


def dollar_curve(date: str, tenors: np.ndarray) -> np.ndarray:
    quoted = {float(tenor): _fred(series, date) / 100 for series, tenor in TREASURY_SERIES.items()}
    return zero_from_par(tenors, np.interp(tenors, list(quoted), list(quoted.values())))


def sterling_curve(date: str, tenors: np.ndarray) -> np.ndarray:
    # The overnight rate compounds daily and is applied to every tenor, as the book has no sterling beyond one year
    return np.full(len(tenors), 365 * np.log(1 + _fred("IUDSOIA", date) / 36500))


def currency_prices(date: str) -> dict[str, float]:
    table = _ecb("EXR/D.USD+GBP.EUR.SP00.A", f"startPeriod={date}&endPeriod={date}")
    return {key[2]: 1 / value for key, value in zip(table["key"], table["OBS_VALUE"])}


def currency_history(start: str, end: str) -> pd.DataFrame:
    table = _ecb("EXR/D.USD+GBP.EUR.SP00.A", f"startPeriod={start}&endPeriod={end}")
    table["currency"] = table["key"].str[2]
    return 1 / table.pivot(index="TIME_PERIOD", columns="currency", values="OBS_VALUE")


def italian_spread(month: str) -> float:
    table = _ecb("IRS/M.IT+DE.L.L40.CI.0000.EUR.N.Z", f"startPeriod={month}&endPeriod={month}")
    yields = table.set_index(table["key"].str[2])["OBS_VALUE"]
    return (yields["IT"] - yields["DE"]) / 100


def _yahoo(tickers: dict[str, str], start: str, end: str, adjusted: bool) -> pd.DataFrame:
    last = pd.Timestamp(end) + pd.Timedelta(days=1)
    prices = yf.download(list(tickers.values()), start=start, end=last, auto_adjust=adjusted, progress=False)["Close"]
    prices.index = prices.index.strftime("%Y-%m-%d")
    return prices[list(tickers.values())].set_axis(list(tickers), axis=1)


def _trailing_yield(ticker: str, date: str, price: float) -> float:
    dividends = yf.Ticker(ticker).dividends
    if dividends.empty:
        return np.nan
    days = dividends.index.tz_localize(None).normalize()
    end = pd.Timestamp(date)
    return dividends[(days > end - pd.DateOffset(years=1)) & (days <= end)].sum() / price


def build_snapshot() -> None:
    settings = load_config()
    date, files = settings["valuation_date"], settings["snapshot"]
    tenors = np.array(load_config("regulation.yaml")["girr"]["tenors"], dtype=float)
    curves = {"EUR": euro_curve(date, tenors), "USD": dollar_curve(date, tenors), "GBP": sterling_curve(date, tenors)}
    pd.DataFrame(curves, index=pd.Index(tenors, name="tenor")).round(8).to_csv(resolve_path(files["curves"]))

    prices = _yahoo(YAHOO_PRICES, date, date, adjusted=False).loc[date]
    table = pd.DataFrame({"price": prices} | {"dividend_yield": {
        name: _trailing_yield(YAHOO_PRICES[name], date, prices[name]) for name in ("AAPL", "JPM", "XOM", "TSM", "Siemens", "Enel")
    }})
    for currency, price in currency_prices(date).items():
        table.loc[currency, "price"] = price
    table.round(6).rename_axis("name").to_csv(resolve_path(files["prices"]))

    spreads = {name: _fred(series, date) / 100 for name, series in SPREAD_SERIES.items()}
    month = (pd.Timestamp(date) - pd.DateOffset(months=1)).strftime("%Y-%m")
    spreads["Italy against Germany, 10 years"] = italian_spread(month)
    pd.Series(spreads, name="spread").round(6).rename_axis("series").to_csv(resolve_path(files["spreads"]))

    start = settings["snapshot"]["history_start"]
    history = _yahoo(YAHOO_HISTORY, start, date, adjusted=True).join(currency_history(start, date))
    history.round(6).rename_axis("date").to_csv(resolve_path(files["history"]))


if __name__ == "__main__":
    build_snapshot()
