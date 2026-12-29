import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.append(str(Path(__file__).resolve().parents[1] / "finetune_csv"))

from evaluate_forecast import evaluate
from prepare_xauusd import convert


def test_convert_maps_mt5_export_to_kronos_columns(tmp_path):
    source, target = tmp_path / "mt5.csv", tmp_path / "out.csv"
    source.write_text(
        "<DATE>\t<TIME>\t<OPEN>\t<HIGH>\t<LOW>\t<CLOSE>\t<TICKVOL>\t<VOL>\t<SPREAD>\n"
        "2024.01.02\t01:15:00\t2064.0\t2066.0\t2063.0\t2065.0\t120\t0\t25\n"
        "2024.01.02\t01:00:00\t2062.0\t2064.5\t2061.0\t2064.0\t95\t0\t30\n"
    )

    convert(source, target)

    out = pd.read_csv(target)
    assert list(out.columns) == ["timestamps", "open", "high", "low", "close", "volume", "amount"]
    assert out["timestamps"].tolist() == ["2024-01-02 01:00:00", "2024-01-02 01:15:00"]
    assert out["close"].tolist() == [2064.0, 2065.0]
    assert out["volume"].tolist() == [95, 120]
    assert out["amount"].tolist() == [0, 0]


class NextCloseUpByTwo:
    """Stands in for KronosPredictor: forecasts last close + 2."""

    def __init__(self):
        self.first_history_end = None

    def predict(self, df, x_timestamp, y_timestamp, pred_len, **kwargs):
        if self.first_history_end is None:
            self.first_history_end = x_timestamp.iloc[-1]
        return pd.DataFrame({"close": np.full(pred_len, df["close"].iloc[-1] + 2.0)})


def rising_candles(rows):
    close = np.arange(rows, dtype=float)
    return pd.DataFrame({
        "timestamps": pd.date_range("2024-01-01", periods=rows, freq="15min"),
        "open": close, "high": close, "low": close, "close": close,
        "volume": 1.0, "amount": 0.0,
    })


def test_evaluate_scores_model_against_unchanged_price():
    df = rising_candles(30)
    predictor = NextCloseUpByTwo()

    result = evaluate(predictor, df, lookback=5, pred_len=5, start=20)

    # Windows start at rows 20 and 25; the close rises by 5 and the model says 2.
    assert result == {"windows": 2, "mae": 3.0, "naive_mae": 5.0, "direction": 1.0}
    assert predictor.first_history_end == df["timestamps"].iloc[19]


def test_evaluate_rejects_a_test_period_shorter_than_the_forecast():
    with pytest.raises(ValueError, match="test period"):
        evaluate(NextCloseUpByTwo(), rising_candles(30), lookback=5, pred_len=20, start=20)
