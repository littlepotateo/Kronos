"""Convert a MetaTrader 5 "Export Bars" file of XAUUSD into the Kronos CSV format."""
import argparse

import pandas as pd


def convert(source, target):
    bars = pd.read_csv(source, sep="\t")
    out = pd.DataFrame({
        "timestamps": pd.to_datetime(bars["<DATE>"] + " " + bars["<TIME>"], format="%Y.%m.%d %H:%M:%S"),
        "open": bars["<OPEN>"],
        "high": bars["<HIGH>"],
        "low": bars["<LOW>"],
        "close": bars["<CLOSE>"],
        "volume": bars["<TICKVOL>"],  # spot gold has no true traded volume
        "amount": 0,
    }).sort_values("timestamps")
    out.to_csv(target, index=False)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="MT5 export (tab separated, intraday timeframe)")
    parser.add_argument("target", help="CSV to write, e.g. data/xauusd_m15.csv")
    args = parser.parse_args()
    rows = convert(args.source, args.target)
    print(f"{len(rows)} bars, {rows['timestamps'].iloc[0]} to {rows['timestamps'].iloc[-1]} -> {args.target}")
