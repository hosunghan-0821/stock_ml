# Pullback ML API

This is a machine learning API project that predicts the "pullback" phenomenon in the stock market. It provides a function to predict the expected adjustment range and duration based on information about a specific stock's rise period.

## Key Features

- **RESTful API**: Provides the prediction model as an API using FastAPI.
- **Machine Learning Model**: Improves prediction accuracy by blending XGBoost and RandomForest models.
- **Data Sources**: Collects data through `pykrx` (for South Korean stocks) and `yfinance` (for international stocks).
- **Automated Pipeline**: The entire process, from data preprocessing and model training to API execution, is automated with scripts.


## API Endpoint

### `/predict/rise`

Predicts the adjustment percentage (%) and the expected adjusted price for a specified stock and its rise period.

-   **URL**: `/predict/rise`
-   **Method**: `POST`
-   **Authentication**: Basic Auth
-   **Request Body**:

    ```json
    {
      "ticker": "AAPL",
      "market": "NASDAQ",
      "start_date": "2023-01-01",
      "end_date": "2023-03-01",
      "material_strength": 3
    }
    ```

-   **Example Request (cURL)**:

    ```bash
    curl -X POST "http://127.0.0.1:8000/predict/rise" \
    -u "username:password" \
    -H "Content-Type: application/json" \
    -d '{
      "ticker": "AAPL",
      "market": "NASDAQ",
      "start_date": "2023-01-01",
      "end_date": "2023-03-15",
      "material_strength": 3
    }'
    ```

-   **Success Response**:

    ```json
    {
        "inputs": {
            "ticker": "AAPL",
            "market": "NASDAQ",
            "start_date": "2023-01-01",
            "end_date": "2023-03-15",
            "material_strength": 3
        },
        "name": "Apple Inc.",
        "predicted_adjust_pct": 8.5,
        "predicted_adjust_price": 160.50
    }
    ```

## Project Structure

```
.
├── app/                # FastAPI application source code
│   ├── model/          # Machine learning model and preprocessing scripts
│   ├── routers/        # API router (endpoint) definitions
│   ├── main.py         # FastAPI app initialization and startup
│   ├── auth.py         # Authentication-related logic
│   └── ...
├── logs/               # Pipeline execution logs
├── run_all.sh          # Full pipeline execution script
├── run_api.sh          # API server execution script
├── pyproject.toml      # Project dependencies and metadata
└── README_en.md        # Project description file (English)
```
