from __future__ import annotations

from pathlib import Path
import textwrap
from typing import Any
import warnings

import pandas as pd
import pytest

from kumo_tspredict import cli


def _write_csv(path: Path, content: str) -> Path:
    path.write_text(textwrap.dedent(content).strip() + "\n", encoding="utf-8")
    return path


def _patch_forecast(monkeypatch: pytest.MonkeyPatch) -> list[tuple[pd.DataFrame, Any]]:
    calls: list[tuple[pd.DataFrame, Any]] = []

    def fake_perform_forecasting(*, df: pd.DataFrame, config: Any) -> pd.DataFrame:
        calls.append((df.copy(), config))
        return pd.DataFrame(
            {
                config.timestamp_column: ["2025-01-01"],
                f"{config.target_column}_forecast": [1.0],
            }
        )

    monkeypatch.setattr(cli, "perform_forecasting", fake_perform_forecasting)
    return calls


def test_generic_csv_defaults_to_first_and_second_columns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    csv_path = _write_csv(
        tmp_path / "sales.csv",
        """
        date,units,price
        2024-01-01,10,2.5
        2024-01-02,12,2.6
        """,
    )
    calls = _patch_forecast(monkeypatch)

    cli.predict(csv_path=csv_path)

    assert len(calls) == 1
    df, config = calls[0]
    assert config.timestamp_column == "date"
    assert config.target_column == "units"
    assert list(df["units"]) == [10, 12]


def test_generic_csv_skips_non_numeric_second_column_when_target_omitted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    csv_path = _write_csv(
        tmp_path / "metrics.csv",
        """
        ds,region,revenue,cost
        2024-01-01,EMEA,100.0,40.0
        2024-01-02,EMEA,110.0,45.0
        """,
    )
    calls = _patch_forecast(monkeypatch)

    cli.predict(csv_path=csv_path)

    _, config = calls[0]
    assert config.timestamp_column == "ds"
    assert config.target_column == "revenue"


def test_generic_csv_sorts_unsorted_timestamps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    csv_path = _write_csv(
        tmp_path / "unsorted.csv",
        """
        dt,val
        2024-01-03,30
        2024-01-01,10
        2024-01-02,20
        """,
    )
    calls = _patch_forecast(monkeypatch)

    cli.predict(csv_path=csv_path)

    df, config = calls[0]
    assert config.timestamp_column == "dt"
    assert config.target_column == "val"
    assert list(df["val"]) == [10, 20, 30]


def test_oecd_long_format_without_aut_infers_first_group_when_target_omitted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    csv_path = _write_csv(
        tmp_path / "oecd_no_aut.csv",
        """
        LOCATION,TIME,Value
        FRA,2020-01,8.1
        DEU,2020-01,3.5
        FRA,2020-02,8.2
        DEU,2020-02,3.6
        """,
    )
    calls = _patch_forecast(monkeypatch)

    cli.predict(csv_path=csv_path)

    _, config = calls[0]
    assert config.timestamp_column == "timestamp"
    assert config.target_column == "DEU"


def test_explicit_timestamp_and_target_override_inferred_columns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    csv_path = _write_csv(
        tmp_path / "custom.csv",
        """
        row_id,event_time,metric_a,metric_b
        1,2024-01-01,5.0,9.0
        2,2024-01-02,6.0,10.0
        """,
    )
    calls = _patch_forecast(monkeypatch)

    cli.main(["--csv", str(csv_path), "--timestamp-col", "event_time", "--target", "metric_b"])

    _, config = calls[0]
    assert config.timestamp_column == "event_time"
    assert config.target_column == "metric_b"


def test_errors_on_fewer_than_two_columns(tmp_path: Path) -> None:
    csv_path = _write_csv(
        tmp_path / "single.csv",
        """
        date
        2024-01-01
        """,
    )
    with pytest.raises(ValueError, match="at least 2 columns"):
        cli.predict(csv_path=csv_path)


def test_errors_when_no_numeric_target_column_exists(tmp_path: Path) -> None:
    csv_path = _write_csv(
        tmp_path / "strings.csv",
        """
        date,label
        2024-01-01,foo
        2024-01-02,bar
        """,
    )
    with pytest.raises(ValueError, match="numeric"):
        cli.predict(csv_path=csv_path)


def test_errors_when_explicit_column_missing(tmp_path: Path) -> None:
    csv_path = _write_csv(
        tmp_path / "simple.csv",
        """
        date,val
        2024-01-01,1.0
        """,
    )
    with pytest.raises(ValueError, match="NOPE"):
        cli.predict(csv_path=csv_path, target_column="NOPE")


def test_main_auto_detects_single_mounted_csv_when_default_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    csv_path = _write_csv(
        tmp_path / "mounted.csv",
        """
        recorded_at,temp
        2024-01-01,21.5
        2024-01-02,22.0
        """,
    )
    monkeypatch.chdir(tmp_path)
    calls = _patch_forecast(monkeypatch)

    cli.main([])

    _, config = calls[0]
    assert config.timestamp_column == "recorded_at"
    assert config.target_column == "temp"


def test_main_requires_csv_when_zero_or_multiple_non_default_csvs_present(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "dir.csv").mkdir()
    with pytest.raises(SystemExit):
        cli.main([])

    _write_csv(tmp_path / "a.csv", "date,v\n2024-01-01,1\n")
    _write_csv(tmp_path / "b.csv", "date,v\n2024-01-01,2\n")
    with pytest.raises(SystemExit):
        cli.main([])
    captured = capsys.readouterr()
    assert "Multiple CSV files found" in captured.err


def test_main_ignores_csv_directory_when_auto_detecting_single_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "folder.csv").mkdir()
    _write_csv(tmp_path / "data.csv", "date,val\n2024-01-01,1\n")
    monkeypatch.chdir(tmp_path)
    calls = _patch_forecast(monkeypatch)

    cli.main([])

    _, config = calls[0]
    assert config.timestamp_column == "date"
    assert config.target_column == "val"


def test_long_format_numeric_location_codes_work_with_omitted_or_explicit_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    csv_path = _write_csv(
        tmp_path / "numeric_loc.csv",
        """
        LOCATION,TIME,Value
        101,2020-01,1.0
        102,2020-01,2.0
        101,2020-02,1.5
        102,2020-02,2.5
        """,
    )
    calls = _patch_forecast(monkeypatch)

    cli.main(["--csv", str(csv_path)])
    assert calls[0][1].target_column == "101"

    cli.main(["--csv", str(csv_path), "--target", "102"])
    assert calls[1][1].target_column == "102"


def test_errors_when_explicit_target_equals_timestamp(tmp_path: Path) -> None:
    csv_path = _write_csv(
        tmp_path / "same_col.csv",
        """
        date,val
        2024-01-01,1.0
        """,
    )
    with pytest.raises(ValueError, match="same as timestamp"):
        cli.predict(csv_path=csv_path, timestamp_column="date", target_column="date")


def test_main_treats_blank_target_and_timestamp_as_omitted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    csv_path = _write_csv(
        tmp_path / "blank_opts.csv",
        """
        dt,value
        2024-01-01,1.0
        2024-01-02,2.0
        """,
    )
    calls = _patch_forecast(monkeypatch)

    cli.main(["--csv", str(csv_path), "--timestamp-col", "", "--target", ""])

    _, config = calls[0]
    assert config.timestamp_column == "dt"
    assert config.target_column == "value"


@pytest.mark.parametrize(
    ("dates", "expected_dates"),
    [
        (
            ["01-Mar-24", "01-Jan-70", "15-FEB-24", "01-Jan-24"],
            ["1970-01-01", "2024-01-01", "2024-02-15", "2024-03-01"],
        ),
        (
            ["02-Feb-2024", " 01-JAN-2024 "],
            ["2024-01-01", "2024-02-02"],
        ),
    ],
)
def test_parses_dd_mmm_yy_and_dd_mmm_yyyy_without_warning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    dates: list[str],
    expected_dates: list[str],
) -> None:
    rows = "\n".join(f"{dt},{idx}" for idx, dt in enumerate(dates, start=1))
    csv_path = _write_csv(tmp_path / "dd_mmm.csv", f"date,val\n{rows}\n")
    calls = _patch_forecast(monkeypatch)

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        cli.predict(csv_path=csv_path)

    df, _ = calls[0]
    assert list(df["date"].dt.strftime("%Y-%m-%d")) == expected_dates


def test_errors_on_unparseable_timestamps(tmp_path: Path) -> None:
    csv_path = _write_csv(
        tmp_path / "bad_dates.csv",
        """
        date,val
        01-Jan-24,1.0
        not-a-date,2.0
        """,
    )
    with pytest.raises(ValueError):
        cli.predict(csv_path=csv_path)


def test_cli_explicit_date_format_parses_custom_and_numeric_dates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    csv_path = _write_csv(
        tmp_path / "compact_dates.csv",
        """
        date,val
        20240201,2.0
        20240101,1.0
        """,
    )
    calls = _patch_forecast(monkeypatch)

    cli.main(["--csv", str(csv_path), "--date-format", "%Y%m%d"])

    df, _ = calls[0]
    assert list(df["date"].dt.strftime("%Y-%m-%d")) == ["2024-01-01", "2024-02-01"]
    assert list(df["val"]) == [1.0, 2.0]
