# kumo-tspredict

Time-series forecasting CLI and FastAPI REST service built on NVIDIA [Kumo-TS](https://github.com/NVIDIA/Kumo-TS) (`kumo-forecast`) with missingness-aware inference.

## Features

- **CLI (`kumo-tspredict`)** and **REST API (`kumo_tspredict.api:app`)** sharing the same CSV preprocessing, column resolution, and forecasting pipeline.
- **Automatic CSV handling**:
  - **Wide CSVs**: any CSV with a timestamp column and one or more numeric target/feature columns.
  - **OECD long-format CSVs**: CSVs containing `TIME`, `LOCATION`, and `Value` columns are automatically pivoted to wide format with `timestamp` as the index column and each `LOCATION` as a channel.
- **Missingness-aware forecasting**: runs `perform_forecasting` with `handle_missingness=True` and `impute_channel_alignment="positional"`.
- **Offline-ready Docker image (`2.0.0`)**: bundles CPU-only PyTorch, `kumo-forecast`, and the local `kumo-forecast-1.2.0` checkpoint.

## Project Structure

```text
.
├── checkpoints/
│   └── kumo-forecast-1.2.0/       # Local model checkpoint (best_model.pt, config_base.json)
├── src/kumo_tspredict/
│   ├── __init__.py
│   ├── api.py                     # FastAPI application (GET /health, POST /predict)
│   └── cli.py                     # CLI entrypoint and shared forecast_from_csv pipeline
├── tests/
│   ├── test_api.py                # FastAPI endpoint tests (mocked model inference)
│   └── test_cli.py                # CLI and CSV resolution tests (mocked model inference)
├── Dockerfile                     # Multi-stage CPU image serving FastAPI by default
├── docker-compose.yml             # Compose service definition for the REST API
├── main.py                        # Wrapper calling kumo_tspredict.cli:main
├── pyproject.toml
└── uv.lock
```

## Setup (Local)

Requires Python `>= 3.12` and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

## Input CSV Format & Column Resolution

1. If the CSV has `TIME`, `LOCATION`, and `Value` columns, it is pivoted to wide format with `timestamp` as the first column and sorted by time.
2. Timestamp column defaults to the first column unless specified (`--timestamp-col` / `timestamp_column`). Timestamps are parsed using `--date-format` / `date_format` when provided; otherwise they are parsed automatically (supporting ISO dates, `DD-MMM-YY`, `DD-MMM-YYYY`, and mixed formats) and sorted ascending if out of order.
3. Target column defaults to the second column if numeric, or the first numeric column other than the timestamp column, unless specified (`--target` / `target_column`).
4. Blank (`""`) target, timestamp, or date format parameters are treated as omitted.

## Checkpoint & Offline Configuration

The local checkpoint (`best_model.pt` and `config_base.json`) can be downloaded from Hugging Face at [`nvidia/Kumo-Forecast` (`kumo-forecast-1.2.0`)](https://huggingface.co/nvidia/Kumo-Forecast/tree/main/kumo-forecast-1.2.0) into `checkpoints/kumo-forecast-1.2.0/`.

Checkpoint selection resolves in this order:

1. Explicit `--ckpt` argument (CLI only)
2. `KUMO_IMPUTE_CKPT` environment variable
3. Local `checkpoints/kumo-forecast-1.2.0/best_model.pt` if present
4. `kumo-forecast` default checkpoint (`hf://nvidia/Kumo-Forecast/kumo-forecast-1.2.0`)

Set `HF_HUB_OFFLINE=1` (or `true` / `yes`) to force `local_files_only=True`.

## CLI Usage

```bash
.venv/bin/kumo-tspredict [OPTIONS]
```

Options:

| Flag | Default | Description |
| --- | --- | --- |
| `--csv` | Auto-detected | Input CSV path. Checks `unemployment_data_europe_oecd_AUT_less.csv`, `unemployment_data_europe_oecd.csv`, or a single `*.csv` in the working directory. |
| `--target` | Auto-resolved | Target column name. |
| `--timestamp-col` | Auto-resolved | Timestamp column name. |
| `--date-format` | Auto-detected | Optional strptime/pandas format for parsing timestamps (e.g. `%d-%b-%y`). |
| `--horizon` | `48` | Number of future steps to forecast (`1..512`). |
| `--ckpt` | Auto-resolved | Local checkpoint directory or `hf://` reference. |
| `--all-channels` | `false` | Return forecasts for all numeric channels instead of only the target column. |
| `--out` | `None` | Optional output CSV path for predictions. |

Example:

```bash
.venv/bin/kumo-tspredict \
  --csv unemployment_data_europe_oecd_AUT_less.csv \
  --target AUT \
  --horizon 12 \
  --out predictions.csv
```

## REST API Usage (FastAPI)

Start the server locally:

```bash
.venv/bin/uvicorn kumo_tspredict.api:app --host 0.0.0.0 --port 8000
```

Interactive OpenAPI docs are available at `http://localhost:8000/docs`.

### `GET /health`

Liveness probe returning:

```json
{"status": "ok"}
```

### `POST /predict`

Accepts `multipart/form-data` with a CSV file and forecast parameters:

| Field | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `file` | file | Yes | — | Input CSV time-series file. |
| `target_column` | string | No | Auto-resolved | Target column name. |
| `timestamp_column` | string | No | Auto-resolved | Timestamp column name. |
| `date_format` | string | No | Auto-detected | Optional strptime/pandas format for parsing timestamps (e.g. `%d-%b-%y`). |
| `forecast_horizon` | integer | No | `48` | Forecast horizon (`1` to `512`). |
| `return_all_channels` | boolean | No | `false` | Include `<channel>_forecast` columns for all numeric channels. |

For security (checkpoints load with pickle/`torch.load` semantics), `impute_ckpt` is configured server-side via `KUMO_IMPUTE_CKPT` or the bundled checkpoint and cannot be overridden per request.

Example request:

```bash
curl -X POST http://localhost:8000/predict \
  -F "file=@unemployment_data_europe_oecd_AUT_less.csv" \
  -F "timestamp_column=timestamp" \
  -F "target_column=AUT" \
  -F "forecast_horizon=6"
```

Example response (`200 OK`):

```json
{
  "timestamp_column": "timestamp",
  "target_column": "AUT",
  "forecast_horizon": 6,
  "predictions": [
    {"timestamp": "2022-12-02T00:00:00", "AUT_forecast": 4.855397568569591},
    {"timestamp": "2023-01-02T00:00:00", "AUT_forecast": 5.234100006040464},
    {"timestamp": "2023-02-02T00:00:00", "AUT_forecast": 4.849038941101253},
    {"timestamp": "2023-03-05T00:00:00", "AUT_forecast": 5.147531636153387},
    {"timestamp": "2023-04-05T00:00:00", "AUT_forecast": 5.116389119646151},
    {"timestamp": "2023-05-06T00:00:00", "AUT_forecast": 5.090408138871007}
  ]
}
```

Error responses:

- `400 Bad Request`: empty or malformed CSV, missing/non-numeric target column, invalid timestamps, or insufficient rows.
- `422 Unprocessable Entity`: missing `file` field or `forecast_horizon` outside `1..512`.

## Docker (`2.0.0`)

Pull the container image (`dmaharana/kumo-tspredict:2.0.0`):

```bash
docker pull dmaharana/kumo-tspredict:2.0.0
```

Or build the image locally:

```bash
docker build -t kumo-tspredict:2.0.0 -t dmaharana/kumo-tspredict:2.0.0 .
```

The container sets `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, and `KUMO_IMPUTE_CKPT=/app/models/kumo-forecast-1.2.0`, exposes port `8000`, and starts the FastAPI server by default.

Run the REST API container:

```bash
docker run --rm -p 8000:8000 dmaharana/kumo-tspredict:2.0.0
```

Or start it with Docker Compose (`docker-compose.yml`):

```bash
docker-compose up -d
```

Send a prediction request with a CSV file and form fields to the running container:

```bash
curl -X POST http://localhost:8000/predict \
  -F "file=@unemployment_data_europe_oecd_AUT_less.csv" \
  -F "timestamp_column=timestamp" \
  -F "target_column=AUT" \
  -F "forecast_horizon=6"
```

Run the CLI inside the container (mounting the working directory to `/data`):

```bash
docker run --rm -v "$PWD":/data dmaharana/kumo-tspredict:2.0.0 \
  kumo-tspredict --csv unemployment_data_europe_oecd_AUT_less.csv \
  --timestamp-col timestamp --target AUT --horizon 12
```

## Testing

Run the unit test suite (31 tests across `tests/test_api.py` and `tests/test_cli.py`, with `perform_forecasting` mocked):

```bash
.venv/bin/pytest -v
```

## References

- **Kumo Knowledge Article**: [NVIDIA Developer — Kumo](https://developer.nvidia.com/topics/ai/agent-knowledge-foundation/kumo)
- **Model Checkpoint Download**: [Hugging Face — `nvidia/Kumo-Forecast` (`kumo-forecast-1.2.0`)](https://huggingface.co/nvidia/Kumo-Forecast/tree/main/kumo-forecast-1.2.0)
- **Container Image**: `dmaharana/kumo-tspredict:2.0.0`
- **Kumo-TS Repository**: [GitHub — `NVIDIA/Kumo-TS`](https://github.com/NVIDIA/Kumo-TS)
