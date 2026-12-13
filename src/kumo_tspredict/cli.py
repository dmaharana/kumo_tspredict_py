from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd
from sdk.forecasting import DEVICE, ForecastingConfig, perform_forecasting

DEFAULT_CKPT_DIR = Path("checkpoints/kumo-forecast-1.2.0")
DEFAULT_CSV_CANDIDATES = (
    Path("unemployment_data_europe_oecd_AUT_less.csv"),
    Path("unemployment_data_europe_oecd.csv"),
)


def _default_csv() -> str:
    for path in DEFAULT_CSV_CANDIDATES:
        if path.is_file():
            return str(path)
    return str(DEFAULT_CSV_CANDIDATES[0])


def _resolve_ckpt(ckpt_arg: str | None) -> str | None:
    candidate = ckpt_arg or os.environ.get("KUMO_IMPUTE_CKPT")
    if candidate:
        return candidate
    if (DEFAULT_CKPT_DIR / "best_model.pt").is_file():
        return str(DEFAULT_CKPT_DIR)
    return None


def _prepare_dataframe(csv_path: Path) -> pd.DataFrame:
    raw_df = pd.read_csv(csv_path)
    if {"TIME", "LOCATION", "Value"}.issubset(raw_df.columns):
        return (
            raw_df.pivot(index="TIME", columns="LOCATION", values="Value")
            .sort_index()
            .reset_index()
            .rename(columns={"TIME": "timestamp"})
        )
    return raw_df


def predict(
    csv_path: str | Path,
    target_column: str = "AUT",
    timestamp_column: str = "timestamp",
    forecast_horizon: int = 48,
    impute_ckpt: str | None = None,
    return_all_channels: bool = False,
    output_csv: str | None = None,
) -> pd.DataFrame:
    print(f"Using device: {DEVICE}")
    df = _prepare_dataframe(Path(csv_path))

    offline = os.environ.get("HF_HUB_OFFLINE", "").lower() in {"1", "true", "yes"}
    config = ForecastingConfig(
        timestamp_column=timestamp_column,
        target_column=target_column,
        forecast_horizon=forecast_horizon,
        handle_missingness=True,
        impute_ckpt=_resolve_ckpt(impute_ckpt),
        impute_channel_alignment="positional",
        return_all_channels=return_all_channels,
        save_preds=output_csv,
        local_files_only=offline,
    )

    results = perform_forecasting(df=df, config=config)
    print(results.head())
    return results


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run Kumo-Forecast missingness-aware forecasting.")
    parser.add_argument("--csv", default=_default_csv(), help="Input CSV path")
    parser.add_argument("--target", default="AUT", help="Target column (or LOCATION after pivot)")
    parser.add_argument("--timestamp-col", default="timestamp", help="Timestamp column name")
    parser.add_argument("--horizon", type=int, default=48, help="Forecast horizon")
    parser.add_argument("--ckpt", default=None, help="Local checkpoint directory or hf:// reference")
    parser.add_argument("--all-channels", action="store_true", help="Return forecasts for all numeric channels")
    parser.add_argument("--out", default=None, help="Optional output CSV path for predictions")
    args = parser.parse_args(argv)

    print("Hello from kumo-tspredict!")
    predict(
        csv_path=args.csv,
        target_column=args.target,
        timestamp_column=args.timestamp_col,
        forecast_horizon=args.horizon,
        impute_ckpt=args.ckpt,
        return_all_channels=args.all_channels,
        output_csv=args.out,
    )


if __name__ == "__main__":
    main()
