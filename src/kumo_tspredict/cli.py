from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import BinaryIO
import warnings

import pandas as pd
from sdk.forecasting import DEVICE, ForecastingConfig, perform_forecasting

DEFAULT_CKPT_DIR = Path("checkpoints/kumo-forecast-1.2.0")
DEFAULT_CSV_CANDIDATES = (
    Path("unemployment_data_europe_oecd_AUT_less.csv"),
    Path("unemployment_data_europe_oecd.csv"),
)


def _discover_csv_files() -> list[Path]:
    return sorted(p for p in Path(".").glob("*.csv") if p.is_file())


def _default_csv() -> str | None:
    for path in DEFAULT_CSV_CANDIDATES:
        if path.is_file():
            return str(path)
    csv_files = _discover_csv_files()
    if len(csv_files) == 1:
        return str(csv_files[0])
    return None


def _resolve_ckpt(ckpt_arg: str | None) -> str | None:
    candidate = ckpt_arg or os.environ.get("KUMO_IMPUTE_CKPT")
    if candidate:
        return candidate
    if (DEFAULT_CKPT_DIR / "best_model.pt").is_file():
        return str(DEFAULT_CKPT_DIR)
    return None


def _prepare_dataframe(csv_source: str | Path | BinaryIO) -> pd.DataFrame:
    raw_df = pd.read_csv(csv_source)
    if {"TIME", "LOCATION", "Value"}.issubset(raw_df.columns):
        pivoted = (
            raw_df.pivot(index="TIME", columns="LOCATION", values="Value")
            .sort_index()
            .reset_index()
            .rename(columns={"TIME": "timestamp"})
        )
        pivoted.columns = [str(c) for c in pivoted.columns]
        return pivoted
    return raw_df


def _resolve_columns(
    df: pd.DataFrame,
    timestamp_column: str | None,
    target_column: str | None,
) -> tuple[str, str]:
    """Resolve timestamp and target column names, defaulting to 1st and 2nd/first-numeric columns."""
    if df.shape[1] < 2:
        raise ValueError(f"Expected at least 2 columns (timestamp and target), got {list(df.columns)}")

    ts_col = timestamp_column or df.columns[0]
    if ts_col not in df.columns:
        raise ValueError(f"Timestamp column {ts_col!r} not found in {list(df.columns)}")

    if not target_column:
        numeric_cols = [c for c in df.select_dtypes(include="number").columns if c != ts_col]
        if not numeric_cols:
            raise ValueError(f"No numeric target column found in {list(df.columns)}")
        second_col = df.columns[1]
        tgt_col = second_col if second_col in numeric_cols else numeric_cols[0]
    else:
        tgt_col = target_column
        if tgt_col not in df.columns:
            raise ValueError(f"Target column {tgt_col!r} not found in {list(df.columns)}")
        if tgt_col == ts_col:
            raise ValueError(f"Target column {tgt_col!r} cannot be the same as timestamp column")

    return str(ts_col), str(tgt_col)


def _parse_timestamps(series: pd.Series, date_format: str | None = None) -> pd.Series:
    """Parse a timestamp column to datetime, using ``date_format`` when provided."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return series

    explicit_format = (date_format or "").strip() or None
    if explicit_format:
        cleaned = (
            series.astype("string")
            if pd.api.types.is_numeric_dtype(series)
            else series.map(lambda v: v.strip() if isinstance(v, str) else v)
        )
        return pd.to_datetime(cleaned, format=explicit_format)

    if pd.api.types.is_numeric_dtype(series):
        return pd.to_datetime(series)

    cleaned = series.map(lambda v: v.strip() if isinstance(v, str) else v)
    for fmt in ("%d-%b-%y", "%d-%b-%Y"):
        try:
            return pd.to_datetime(cleaned, format=fmt)
        except ValueError:
            pass

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            return pd.to_datetime(cleaned)
    except (ValueError, UserWarning):
        return pd.to_datetime(cleaned, format="mixed")


def forecast_from_csv(
    csv_source: str | Path | BinaryIO,
    target_column: str | None = None,
    timestamp_column: str | None = None,
    forecast_horizon: int = 48,
    impute_ckpt: str | None = None,
    return_all_channels: bool = False,
    output_csv: str | None = None,
    date_format: str | None = None,
) -> tuple[pd.DataFrame, str, str]:
    """Load CSV data, resolve columns, and run forecasting, returning (results, ts_col, tgt_col)."""
    df = _prepare_dataframe(csv_source)
    ts_col, tgt_col = _resolve_columns(df, timestamp_column, target_column)

    df[ts_col] = _parse_timestamps(df[ts_col], date_format=date_format)
    if not df[ts_col].is_monotonic_increasing:
        df = df.sort_values(ts_col).reset_index(drop=True)

    offline = os.environ.get("HF_HUB_OFFLINE", "").lower() in {"1", "true", "yes"}
    config = ForecastingConfig(
        timestamp_column=ts_col,
        target_column=tgt_col,
        forecast_horizon=forecast_horizon,
        handle_missingness=True,
        impute_ckpt=_resolve_ckpt(impute_ckpt),
        impute_channel_alignment="positional",
        return_all_channels=return_all_channels,
        save_preds=output_csv,
        local_files_only=offline,
    )

    results = perform_forecasting(df=df, config=config)
    return results, ts_col, tgt_col


def predict(
    csv_path: str | Path,
    target_column: str | None = None,
    timestamp_column: str | None = None,
    forecast_horizon: int = 48,
    impute_ckpt: str | None = None,
    return_all_channels: bool = False,
    output_csv: str | None = None,
    date_format: str | None = None,
) -> pd.DataFrame:
    print(f"Using device: {DEVICE}")
    results, _, _ = forecast_from_csv(
        csv_source=Path(csv_path),
        target_column=target_column,
        timestamp_column=timestamp_column,
        forecast_horizon=forecast_horizon,
        impute_ckpt=impute_ckpt,
        return_all_channels=return_all_channels,
        output_csv=output_csv,
        date_format=date_format,
    )
    print(results.head())
    return results


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run Kumo-Forecast missingness-aware forecasting.")
    parser.add_argument("--csv", default=_default_csv(), help="Input CSV path")
    parser.add_argument(
        "--target",
        default=None,
        help="Target column (defaults to 2nd column or first numeric column)",
    )
    parser.add_argument(
        "--timestamp-col",
        default=None,
        help="Timestamp column name (defaults to 1st column)",
    )
    parser.add_argument(
        "--date-format",
        default=None,
        help="Optional strptime/pandas format for parsing timestamps (e.g. %%d-%%b-%%y)",
    )
    parser.add_argument("--horizon", type=int, default=48, help="Forecast horizon")
    parser.add_argument("--ckpt", default=None, help="Local checkpoint directory or hf:// reference")
    parser.add_argument("--all-channels", action="store_true", help="Return forecasts for all numeric channels")
    parser.add_argument("--out", default=None, help="Optional output CSV path for predictions")
    args = parser.parse_args(argv)

    if not args.csv:
        csv_files = _discover_csv_files()
        if len(csv_files) > 1:
            names = ", ".join(p.name for p in csv_files)
            parser.error(f"Multiple CSV files found ({names}); pass --csv to choose one")
        parser.error("--csv is required when no default CSV is found in the working directory")

    print("Hello from kumo-tspredict!")
    predict(
        csv_path=args.csv,
        target_column=args.target,
        timestamp_column=args.timestamp_col,
        forecast_horizon=args.horizon,
        impute_ckpt=args.ckpt,
        return_all_channels=args.all_channels,
        output_csv=args.out,
        date_format=args.date_format,
    )


if __name__ == "__main__":
    main()
