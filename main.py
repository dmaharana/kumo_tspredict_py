from pathlib import Path

import pandas as pd
from sdk.forecasting import ForecastingConfig, perform_forecasting, DEVICE

LOCAL_IMPUTE_CKPT = Path("checkpoints/kumo-forecast-1.2.0")


def main():
    print("Hello from kumo-tspredict!")
    predict()


def predict():
    print(f"Using device: {DEVICE}")

    # Load and pivot long-format OECD data into wide time-series (TIME x LOCATION)
    #raw_df = pd.read_csv("unemployment_data_europe_oecd.csv")
    raw_df = pd.read_csv("unemployment_data_europe_oecd_AUT_less.csv")
    target_location = "AUT"
    #target_location = "OECD"

    df = (
        raw_df.pivot(index="TIME", columns="LOCATION", values="Value")
        .sort_index()
        .reset_index()
        .rename(columns={"TIME": "timestamp"})
    )

    impute_ckpt = str(LOCAL_IMPUTE_CKPT) if (LOCAL_IMPUTE_CKPT / "best_model.pt").exists() else None

    config = ForecastingConfig(
        timestamp_column="timestamp",
        target_column=target_location,
        forecast_horizon=48,             # native is 24; longer uses AR
        handle_missingness=True,         # required for this checkpoint
        impute_ckpt=impute_ckpt,
        impute_channel_alignment="positional",
        # Optional useful settings:
        # return_all_channels=True,          # return forecasts for all numeric columns
        # seq_len=96,                        # matches the missingness model
    )

    results = perform_forecasting(df=df, config=config)
    print(results.head())

if __name__ == "__main__":
    main()
