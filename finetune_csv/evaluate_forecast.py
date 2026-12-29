"""Score a fine-tuned model on the test period against "the price stays where it is"."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
from config_loader import CustomFinetuneConfig
from model import Kronos, KronosPredictor, KronosTokenizer

FEATURES = ["open", "high", "low", "close", "volume", "amount"]


def evaluate(predictor, df, lookback, pred_len, start, sample_count=5):
    """Forecast consecutive, non-overlapping windows from row `start` and score the last close of each."""
    errors, naive_errors, hits = [], [], []
    for s in range(max(start, lookback), len(df) - pred_len + 1, pred_len):
        past, future = df.iloc[s - lookback:s], df.iloc[s:s + pred_len]
        pred = predictor.predict(
            past[FEATURES], past["timestamps"], future["timestamps"],
            pred_len=pred_len, sample_count=sample_count, verbose=False,
        )
        last = past["close"].iloc[-1]
        forecast, actual = pred["close"].iloc[-1], future["close"].iloc[-1]
        errors.append(abs(forecast - actual))
        naive_errors.append(abs(last - actual))
        hits.append(np.sign(forecast - last) == np.sign(actual - last))

    if not hits:
        raise ValueError(f"The test period is shorter than one forecast of {pred_len} bars.")
    return {
        "windows": len(hits),
        "mae": float(np.mean(errors)),
        "naive_mae": float(np.mean(naive_errors)),
        "direction": float(np.mean(hits)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="the YAML file used for training")
    parser.add_argument("--samples", type=int, default=5, help="forecast paths averaged per window")
    args = parser.parse_args()

    config = CustomFinetuneConfig(args.config)
    df = pd.read_csv(config.data_path, parse_dates=["timestamps"]).sort_values("timestamps")
    predictor = KronosPredictor(
        Kronos.from_pretrained(config.basemodel_best_model_path),
        KronosTokenizer.from_pretrained(config.finetuned_tokenizer_path),
        max_context=config.max_context,
        clip=config.clip,
    )
    start = int(len(df) * (config.train_ratio + config.val_ratio))
    result = evaluate(predictor, df, config.lookback_window, config.predict_window, start, args.samples)
    print(f"windows={result['windows']} MAE={result['mae']:.2f} "
          f"naive={result['naive_mae']:.2f} direction={result['direction']:.1%}")
