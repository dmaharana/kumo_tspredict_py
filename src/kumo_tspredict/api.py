from __future__ import annotations

import math
from typing import Annotated, Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
import pandas as pd
from pydantic import BaseModel

from kumo_tspredict import cli

app = FastAPI(title="Kumo-TS Predict API", version="0.1.0")


class PredictResponse(BaseModel):
    """Response payload returned by POST /predict."""

    timestamp_column: str
    target_column: str
    forecast_horizon: int
    predictions: list[dict[str, Any]]


def _serialize_value(value: Any) -> Any:
    if pd.isna(value):
        return None
    if hasattr(value, "isoformat"):
        return value.isoformat()
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _serialize_predictions(results: pd.DataFrame) -> list[dict[str, Any]]:
    return [
        {str(key): _serialize_value(value) for key, value in row.items()}
        for row in results.to_dict(orient="records")
    ]


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness probe endpoint."""
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(
    file: Annotated[UploadFile, File(description="Input CSV time-series file")],
    target_column: Annotated[
        str | None,
        Form(description="Target column name (defaults to 2nd column or first numeric column)"),
    ] = None,
    timestamp_column: Annotated[
        str | None,
        Form(description="Timestamp column name (defaults to 1st column)"),
    ] = None,
    date_format: Annotated[
        str | None,
        Form(description="Optional strptime/pandas format for parsing timestamps (e.g. %d-%b-%y)"),
    ] = None,
    forecast_horizon: Annotated[
        int,
        Form(ge=1, le=512, description="Forecast horizon"),
    ] = 48,
    return_all_channels: Annotated[
        bool,
        Form(description="Return forecasts for all numeric channels"),
    ] = False,
) -> PredictResponse:
    """Run Kumo-Forecast on an uploaded CSV file and return predictions as JSON."""
    try:
        file.file.seek(0)
        results, ts_col, tgt_col = cli.forecast_from_csv(
            csv_source=file.file,
            target_column=target_column or None,
            timestamp_column=timestamp_column or None,
            forecast_horizon=forecast_horizon,
            return_all_channels=return_all_channels,
            date_format=date_format or None,
        )
    except (ValueError, pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return PredictResponse(
        timestamp_column=ts_col,
        target_column=tgt_col,
        forecast_horizon=forecast_horizon,
        predictions=_serialize_predictions(results),
    )
