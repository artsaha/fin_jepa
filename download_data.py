"""

Download an S&P 500 price panel via yfinance and compute returns from it.

Converted from y_data.ipynb, plus the prices_to_returns() step duplicated across
experiments.py / dwt_filtering.py / systemic_risk.py / lag_exp.py. Run this first to
(re)generate price_raw_201x180.csv and returns_180.csv; the other scripts consume those.

Use --trading-days to control the window length and --returns-type {log,simple} to
control how prices are turned into returns.


The thesis panel (returns_1260x180.csv, shipped with this code) was produced with log returns.
Yahoo Finance revises adjusted prices over time, so a fresh download will not match it exactly.


"""


import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
import pandas_market_calendars as mcal

REPO_ROOT = Path(__file__).resolve().parent


def resolve(path_str: str, root: Path = REPO_ROOT) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else root / p


def get_trading_window(start_date: str, num_trading_days: int):
    """Return the exact trading-day index and an end date suitable for yfinance.

    yfinance treats `end` as exclusive, so we add one calendar day after the
    final trading day to make sure that row is included.
    """
    nyse = mcal.get_calendar("NYSE")
    start = pd.Timestamp(start_date)
    lookahead_end = start + pd.DateOffset(days=num_trading_days * 2)

    schedule = nyse.schedule(start_date=start, end_date=lookahead_end)
    trading_days = pd.DatetimeIndex(mcal.date_range(schedule, frequency="1D")).tz_localize(None).normalize()
    trading_days = trading_days[:num_trading_days]

    last_trading_day = trading_days[-1]
    download_end = (last_trading_day + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    return trading_days, trading_days[0].strftime("%Y-%m-%d"), download_end


def download_price_panel(tickers_csv: Path, start_date: str, trading_days: int, target_tickers: int) -> pd.DataFrame:
    stocks = pd.read_csv(tickers_csv)
    symbols = stocks[["Symbol"]].dropna().copy()
    candidate_tickers = symbols["Symbol"].drop_duplicates().tolist()
    print(f"Loaded {len(candidate_tickers)} candidate tickers")

    expected_index, download_start, download_end = get_trading_window(start_date, num_trading_days=trading_days)
    print(f"Requested start: {start_date}")
    print(f"First trading day: {download_start}")
    print(f"Exclusive download end: {download_end}")
    print(f"Downloading {len(candidate_tickers)} candidates to keep {target_tickers} valid tickers")

    raw_data = yf.download(
        tickers=candidate_tickers,
        start=download_start,
        end=download_end,
        auto_adjust=True,
        progress=False,
    )["Close"]

    if isinstance(raw_data, pd.Series):
        raw_data = raw_data.to_frame()

    raw_data.index = pd.DatetimeIndex(raw_data.index).tz_localize(None).normalize()
    aligned_data = raw_data.reindex(expected_index)

    valid_tickers = [
        ticker for ticker in candidate_tickers
        if ticker in aligned_data.columns and aligned_data[ticker].notna().sum() == trading_days
    ]

    if len(valid_tickers) < target_tickers:
        raise ValueError(f"Only found {len(valid_tickers)} tickers with a full {trading_days}-day history")

    tickers = valid_tickers[:target_tickers]
    data = aligned_data.loc[:, tickers]
    print(f"Kept {len(tickers)} valid tickers")
    print(data.shape)

    data.index.name = "Date"
    data.columns.name = "Ticker"
    return data


RETURN_TYPES = ("log", "simple")


def prices_to_returns(df_prices: pd.DataFrame, returns_type: str = "log") -> pd.DataFrame:
    if returns_type == "log":
        returns = np.log(df_prices).diff()
    elif returns_type == "simple":
        returns = df_prices.pct_change()
    else:
        raise ValueError(f"Unknown returns_type {returns_type!r}, expected one of {RETURN_TYPES}")

    returns = returns.replace([np.inf, -np.inf], np.nan).dropna(how="any")
    returns.index.name = "Date"
    returns.columns.name = "Ticker"
    return returns


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tickers-csv", default="sp500_companies.csv", help="CSV with a Symbol column listing candidate tickers")
    p.add_argument("--data-root", default=str(REPO_ROOT), help="Base directory for relative paths (default: repo root)")
    p.add_argument("--start-date", default="2023-01-01")
    p.add_argument("--trading-days", type=int, default=201)
    p.add_argument("--target-tickers", type=int, default=180)
    p.add_argument("--price-csv-out", default=None, help="Where to save the downloaded price panel (default: price_raw_{trading-days}x{target-tickers}.csv)")
    p.add_argument("--returns-csv-out", default=None, help="Where to save the computed returns (default: returns_{trading-days}x{target-tickers}.csv)")
    p.add_argument("--returns-type", choices=RETURN_TYPES, default="log", help="Type of returns to compute from prices")
    p.add_argument("--skip-download", action="store_true", help="Reuse an existing --price-csv-out instead of downloading")
    args = p.parse_args()

    suffix = f"{args.trading_days}x{args.target_tickers}"
    if args.price_csv_out is None:
        args.price_csv_out = f"price_raw_{suffix}.csv"
    if args.returns_csv_out is None:
        args.returns_csv_out = f"returns_{suffix}.csv"
    return args


def main():
    args = parse_args()
    data_root = Path(args.data_root)
    tickers_csv = resolve(args.tickers_csv, data_root)
    price_csv_out = resolve(args.price_csv_out, data_root)
    returns_csv_out = resolve(args.returns_csv_out, data_root)

    if args.skip_download:
        if not price_csv_out.exists():
            raise FileNotFoundError(f"--skip-download given but {price_csv_out} does not exist")
        prices = pd.read_csv(price_csv_out, parse_dates=["Date"]).set_index("Date")
        prices.columns.name = "Ticker"
        print(f"Loaded existing price panel from {price_csv_out}: {prices.shape}")
    else:
        prices = download_price_panel(
            tickers_csv=tickers_csv,
            start_date=args.start_date,
            trading_days=args.trading_days,
            target_tickers=args.target_tickers,
        )
        price_csv_out.parent.mkdir(parents=True, exist_ok=True)
        prices.to_csv(price_csv_out, index=True, date_format="%Y-%m-%d")
        print(f"Saved {prices.shape} to {price_csv_out}")

    returns = prices_to_returns(prices, returns_type=args.returns_type)
    returns_csv_out.parent.mkdir(parents=True, exist_ok=True)
    returns.to_csv(returns_csv_out, index=True, date_format="%Y-%m-%d")
    print(f"Saved {returns.shape} {args.returns_type} returns to {returns_csv_out}")


if __name__ == "__main__":
    main()
