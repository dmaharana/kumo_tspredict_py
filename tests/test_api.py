from __future__ import annotations

import textwrap
from typing import Any
import warnings

from fastapi.testclient import TestClient
import pandas as pd
import pytest

from kumo_tspredict import cli
from kumo_tspredict.api import app

client = TestClient(app)


def _patch_forecast(monkeypatch: pytest.MonkeyPatch) -> list[tuple[pd.DataFrame, Any]]:
    calls: list[tuple[pd.DataFrame, Any]] = []

    def fake_perform_forecasting(*, df: pd.DataFrame, config: Any) -> pd.DataFrame:
        calls.append((df.copy(), config))
        timestamps = pd.date_range("2025-01-01", periods=2, freq="D")
        data: dict[str, Any] = {
            config.timestamp_column: timestamps,
            f"{config.target_column}_forecast": [1.5, 2.5],
        }
        if config.return_all_channels:
            for col in df.select_dtypes(include="number").columns:
                if col != config.target_column:
                    data[f"{col}_forecast"] = [10.0, 20.0]
        return pd.DataFrame(data)

    monkeypatch.setattr(cli, "perform_forecasting", fake_perform_forecasting)
    return calls


def test_health_endpoint() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_with_defaults_returns_json_and_iso_timestamps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _patch_forecast(monkeypatch)
    csv_bytes = textwrap.dedent(
        """
        date,units,price
        2024-01-01,10,2.5
        2024-01-02,12,2.6
        """
    ).strip().encode("utf-8")

    response = client.post(
        "/predict",
        files={"file": ("sales.csv", csv_bytes, "text/csv")},
    )

    assert response.status_code == 200
    assert response.json() == {
        "timestamp_column": "date",
        "target_column": "units",
        "forecast_horizon": 48,
        "predictions": [
            {"date": "2025-01-01T00:00:00", "units_forecast": 1.5},
            {"date": "2025-01-02T00:00:00", "units_forecast": 2.5},
        ],
    }
    assert len(calls) == 1
    assert calls[0][1].forecast_horizon == 48
    assert calls[0][1].return_all_channels is False


def test_predict_forwards_explicit_parameters(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _patch_forecast(monkeypatch)
    csv_bytes = textwrap.dedent(
        """
        row_id,event_time,metric_a,metric_b
        1,2024-01-02,5.0,9.0
        2,2024-01-01,6.0,10.0
        """
    ).strip().encode("utf-8")

    response = client.post(
        "/predict",
        files={"file": ("custom.csv", csv_bytes, "text/csv")},
        data={
            "timestamp_column": "event_time",
            "target_column": "metric_b",
            "forecast_horizon": "12",
            "return_all_channels": "true",
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["timestamp_column"] == "event_time"
    assert payload["target_column"] == "metric_b"
    assert payload["forecast_horizon"] == 12
    assert payload["predictions"][0] == {
        "event_time": "2025-01-01T00:00:00",
        "metric_b_forecast": 1.5,
        "row_id_forecast": 10.0,
        "metric_a_forecast": 10.0,
    }
    df, config = calls[0]
    assert list(df["metric_b"]) == [10.0, 9.0]
    assert config.forecast_horizon == 12
    assert config.return_all_channels is True


def test_predict_pivots_oecd_long_format_csv(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _patch_forecast(monkeypatch)
    csv_bytes = textwrap.dedent(
        """
        LOCATION,TIME,Value
        FRA,2020-01,8.1
        DEU,2020-01,3.5
        FRA,2020-02,8.2
        DEU,2020-02,3.6
        """
    ).strip().encode("utf-8")

    response = client.post(
        "/predict",
        files={"file": ("oecd.csv", csv_bytes, "text/csv")},
        data={"target_column": "FRA"},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["timestamp_column"] == "timestamp"
    assert payload["target_column"] == "FRA"
    assert calls[0][1].target_column == "FRA"


def test_predict_treats_blank_column_params_as_omitted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _patch_forecast(monkeypatch)
    csv_bytes = b"dt,value\n2024-01-01,1.0\n2024-01-02,2.0\n"

    response = client.post(
        "/predict",
        files={"file": ("blank.csv", csv_bytes, "text/csv")},
        data={"timestamp_column": "", "target_column": ""},
    )

    assert response.status_code == 200
    assert calls[0][1].timestamp_column == "dt"
    assert calls[0][1].target_column == "value"


def test_predict_uses_server_checkpoint_even_if_client_sends_impute_ckpt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _patch_forecast(monkeypatch)
    monkeypatch.setenv("KUMO_IMPUTE_CKPT", "/server/configured/ckpt")
    csv_bytes = b"dt,value\n2024-01-01,1.0\n2024-01-02,2.0\n"

    response = client.post(
        "/predict",
        files={"file": ("data.csv", csv_bytes, "text/csv")},
        data={"impute_ckpt": "/attacker/supplied/ckpt.pt"},
    )

    assert response.status_code == 200
    assert calls[0][1].impute_ckpt == "/server/configured/ckpt"


def test_predict_rejects_empty_csv_and_invalid_columns() -> None:
    empty_resp = client.post(
        "/predict",
        files={"file": ("empty.csv", b"", "text/csv")},
    )
    assert empty_resp.status_code == 400

    missing_col_resp = client.post(
        "/predict",
        files={"file": ("simple.csv", b"date,val\n2024-01-01,1.0\n", "text/csv")},
        data={"target_column": "NOPE"},
    )
    assert missing_col_resp.status_code == 400
    assert "NOPE" in missing_col_resp.json()["detail"]


def test_predict_rejects_invalid_horizon_and_missing_file() -> None:
    bad_horizon = client.post(
        "/predict",
        files={"file": ("simple.csv", b"date,val\n2024-01-01,1.0\n", "text/csv")},
        data={"forecast_horizon": "0"},
    )
    assert bad_horizon.status_code == 422

    missing_file = client.post("/predict")
    assert missing_file.status_code == 422


def test_predict_accepts_dd_mmm_yy_timestamps_without_warning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _patch_forecast(monkeypatch)
    csv_bytes = textwrap.dedent(
        """
        date,units
        01-Feb-24,20
        01-Jan-24,10
        """
    ).strip().encode("utf-8")

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        response = client.post(
            "/predict",
            files={"file": ("dd_mmm_yy.csv", csv_bytes, "text/csv")},
        )

    assert response.status_code == 200
    df, _ = calls[0]
    assert list(df["date"].dt.strftime("%Y-%m-%d")) == ["2024-01-01", "2024-02-01"]
    assert list(df["units"]) == [10, 20]


def test_predict_rejects_unparseable_timestamps() -> None:
    resp = client.post(
        "/predict",
        files={"file": ("bad_dates.csv", b"date,val\n01-Jan-24,1.0\nbad-date,2.0\n", "text/csv")},
    )
    assert resp.status_code == 400


def test_predict_uses_explicit_date_format_form_field(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _patch_forecast(monkeypatch)
    csv_bytes = textwrap.dedent(
        """
        date,units
        01/02/2024,10
        02/03/2024,20
        """
    ).strip().encode("utf-8")

    response = client.post(
        "/predict",
        files={"file": ("eu_dates.csv", csv_bytes, "text/csv")},
        data={"date_format": "%d/%m/%Y"},
    )

    assert response.status_code == 200
    df, _ = calls[0]
    assert list(df["date"].dt.strftime("%Y-%m-%d")) == ["2024-02-01", "2024-03-02"]


def test_predict_blank_date_format_uses_default_behavior(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _patch_forecast(monkeypatch)
    csv_bytes = b"date,units\n01-Feb-24,20\n01-Jan-24,10\n"

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        response = client.post(
            "/predict",
            files={"file": ("dd_mmm_yy.csv", csv_bytes, "text/csv")},
            data={"date_format": ""},
        )

    assert response.status_code == 200
    df, _ = calls[0]
    assert list(df["date"].dt.strftime("%Y-%m-%d")) == ["2024-01-01", "2024-02-01"]


def test_predict_rejects_mismatched_date_format() -> None:
    resp = client.post(
        "/predict",
        files={"file": ("iso.csv", b"date,val\n2024-01-01,1.0\n2024-01-02,2.0\n", "text/csv")},
        data={"date_format": "%d-%b-%y"},
    )
    assert resp.status_code == 400
