# AutoML Studio

A no-code machine learning platform that lets anyone upload a dataset, pick a task, and get a trained model with explainability, experiment tracking, and data drift monitoring — without writing a single line of code.

## Features

- **Classification** — predict categories (e.g. spam vs. not spam) using XGBoost
- **Regression** — predict numeric values (e.g. price, salary) using XGBoost
- **Time-Series Forecasting** — forecast future values using ARIMA
- **Clustering** — discover natural groups in data using KMeans
- **Explainability** — SHAP feature importance shows *why* a model made its predictions
- **Experiment Tracking** — every training run is logged with MLflow (parameters, metrics, model artifacts)
- **Data Drift Detection** — statistical tests (Kolmogorov-Smirnov, Chi-squared) flag when new data has drifted from the original training data

## Tech Stack

| Layer | Technology |
|---|---|
| Frontend | Streamlit |
| Backend API | FastAPI |
| ML Models | Scikit-learn, XGBoost, Statsmodels |
| Explainability | SHAP |
| Experiment Tracking | MLflow |
| Drift Detection | SciPy (statistical hypothesis testing) |
| Containerization | Docker, Docker Compose |

## Architecture

```
┌─────────────┐      HTTP       ┌─────────────┐
│  Streamlit  │ ───────────────▶│   FastAPI   │
│  Frontend   │ ◀─────────────── │   Backend   │
└─────────────┘                 └──────┬──────┘
                                        │
                        ┌───────────────┼───────────────┐
                        ▼               ▼               ▼
                  ┌──────────┐   ┌──────────┐    ┌──────────┐
                  │ XGBoost/ │   │  SHAP /  │    │  MLflow  │
                  │ ARIMA /  │   │  SciPy   │    │ Tracking │
                  │  KMeans  │   │          │    │          │
                  └──────────┘   └──────────┘    └──────────┘
```

The frontend never trains models directly — it sends the uploaded data to the backend over HTTP, which handles all the machine learning, explainability, and logging, then returns results as JSON for the UI to display.

## Project Structure

```
AutoML-Studio/
├── backend/
│   ├── __init__.py
│   └── main.py              # FastAPI app with all ML endpoints
├── frontend/
│   ├── app.py                # Home page
│   └── pages/
│       ├── 1_Classification.py
│       ├── 2_Regression.py
│       ├── 3_Time_Series.py
│       ├── 4_Clustering.py
│       └── 5_Data_Drift.py
├── data/                      # Sample datasets for testing
├── requirements.txt
├── Dockerfile.backend
├── Dockerfile.frontend
├── docker-compose.yml
└── README.md
```

## Getting Started

### Option 1 — Run locally

**Prerequisites:** Python 3.12, pip

1. Clone the repository and navigate into it:
   ```bash
   git clone <your-repo-url>
   cd AutoML-Studio
   ```

2. Create a virtual environment and install dependencies:
   ```bash
   python -m venv venv
   venv\Scripts\activate          # Windows
   source venv/bin/activate       # Mac/Linux
   pip install -r requirements.txt
   ```

3. Start the backend (Terminal 1):
   ```bash
   uvicorn backend.main:app --reload --port 8000
   ```

4. Start the frontend (Terminal 2):
   ```bash
   streamlit run frontend/app.py
   ```

5. Open `http://localhost:8501` in your browser.

6. (Optional) View experiment tracking dashboard (Terminal 3):
   ```bash
   mlflow ui --port 5000
   ```
   Open `http://localhost:5000`.

### Option 2 — Run with Docker

**Prerequisites:** Docker, Docker Compose

```bash
docker-compose up --build
```

Then open `http://localhost:8501` in your browser. The frontend and backend run in separate containers and communicate over Docker's internal network.

To stop:
```bash
docker-compose down
```

## API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | Health check |
| `/train` | POST | Train a classification model |
| `/train_regression` | POST | Train a regression model |
| `/train_timeseries` | POST | Generate a time-series forecast |
| `/train_clustering` | POST | Run clustering on a dataset |
| `/check_drift` | POST | Compare two datasets for data drift |

Interactive API documentation is available at `http://localhost:8000/docs` once the backend is running.

## Sample Data

The `data/` folder includes sample CSVs for testing each feature:
- `sample_classification.csv` — predict whether a customer purchased (target: `purchased`)
- `sample_regression.csv` — predict house price (target: `price`)
- `sample_timeseries.csv` — monthly sales data for forecasting
- `sample_classification_drifted.csv` — a shifted version of the classification data, for testing drift detection

## How It Works

1. **Classification & Regression** — the backend splits the uploaded data 80/20 into train/test sets, trains an XGBoost model, and returns standard performance metrics along with SHAP feature importance scores.
2. **Time-Series** — the backend fits an ARIMA(1,1,1) model on the historical values and forecasts the requested number of future periods.
3. **Clustering** — the backend scales all numeric columns and runs KMeans, returning cluster assignments and a silhouette score to measure cluster quality.
4. **Experiment Tracking** — every classification/regression run is logged to MLflow with its parameters, metrics, and the trained model itself, viewable in the MLflow UI.
5. **Drift Detection** — for each shared column between two datasets, a Kolmogorov-Smirnov test (numeric) or Chi-squared test (categorical) checks whether the new data's distribution has shifted significantly from the original.

## License

This project is open source and available for personal and educational use.




<img width="1902" height="963" alt="Screenshot (59)" src="https://github.com/user-attachments/assets/352c990d-db8f-4eb6-8acb-88e2bb3ee836" />


<img width="1896" height="935" alt="Screenshot (70)" src="https://github.com/user-attachments/assets/ff2a88f7-f2c3-4427-ac2c-d4f506803b23" />


<img width="1345" height="639" alt="Screenshot (68)" src="https://github.com/user-attachments/assets/e9433828-34da-4b39-9456-00b66dea9806" />

