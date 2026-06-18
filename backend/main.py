"""
AutoML Studio - Backend API
This FastAPI app exposes endpoints for:
- /train               -> Classification (XGBoost)
- /train_regression    -> Regression (XGBoost)
- /train_timeseries    -> Time-series forecasting (Statsmodels ARIMA)
- /train_clustering    -> Clustering (Scikit-learn KMeans)

Run this with: uvicorn backend.main:app --reload --port 8000
"""
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
import pandas as pd
import numpy as np
import io
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    mean_absolute_error, mean_squared_error, r2_score, silhouette_score
)
from sklearn.cluster import KMeans
from xgboost import XGBClassifier, XGBRegressor
from statsmodels.tsa.arima.model import ARIMA
import shap
import mlflow
import mlflow.sklearn
from scipy import stats

# Create the FastAPI app instance
app = FastAPI(title="AutoML Studio API")

# MLflow setup - all runs get saved into a local "mlruns" folder
# (created automatically in the directory where you run uvicorn from).
# experiment names group related runs together in the MLflow UI.
mlflow.set_tracking_uri("file:./mlruns")


def get_shap_feature_importance(model, X_test, feature_names):
    """
    Computes SHAP values for a trained tree-based model (XGBoost) and
    returns the average absolute impact of each feature on predictions.

    SHAP (SHapley Additive exPlanations) tells us how much each feature
    pushed the prediction up or down, on average, across all test rows.
    Higher value = that feature mattered more to the model's decisions.

    Returns a list of {"feature": name, "importance": value} sorted
    from most to least important, so the frontend can plot it directly.
    """
    # TreeExplainer is built specifically for tree-based models like XGBoost
    # and is much faster than the general-purpose SHAP explainer
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)

    # For binary/regression, shap_values is a 2D array (rows x features).
    # For multi-class classification, it can be a list of arrays (one per class) -
    # in that case we average across classes to get one importance per feature.
    if isinstance(shap_values, list):
        shap_values = np.mean(np.abs(np.array(shap_values)), axis=0)
    else:
        shap_values = np.abs(shap_values)

    # Average the absolute SHAP value for each feature across all test rows
    mean_abs_shap = shap_values.mean(axis=0)

    importance = [
        {"feature": str(name), "importance": round(float(value), 4)}
        for name, value in zip(feature_names, mean_abs_shap)
    ]

    # Sort so the most influential feature appears first
    importance.sort(key=lambda x: x["importance"], reverse=True)
    return importance


@app.get("/")
def health_check():
    """
    Simple endpoint to confirm the API is running.
    Visiting http://localhost:8000/ in a browser should show this.
    """
    return {"status": "AutoML Studio API is running"}


@app.post("/train")
async def train_model(
    file: UploadFile = File(...),
    target_column: str = Form(...)
):
    """
    Trains an XGBoost classification model.

    Parameters (sent as form-data, not JSON, because we're uploading a file):
    - file: the CSV file
    - target_column: name of the column to predict

    Returns:
    - accuracy, precision, recall, f1 score
    - number of rows used for training/testing
    """
    # Step 1 - Read the uploaded file into a pandas DataFrame
    contents = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(contents))
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read file. Make sure it's a valid CSV.")

    # Step 2 - Validate the target column exists
    if target_column not in df.columns:
        raise HTTPException(
            status_code=400,
            detail=f"Column '{target_column}' not found. Available columns: {df.columns.tolist()}"
        )

    # Step 3 - Separate features (X) from target (y)
    X = df.drop(columns=[target_column])
    y = df[target_column]

    # Step 4 - Encode any non-numeric feature columns
    for col in X.columns:
        if X[col].dtype == "object":
            X[col] = LabelEncoder().fit_transform(X[col])

    # Step 5 - Encode the target column if it's not already numeric
    if y.dtype == "object":
        y = LabelEncoder().fit_transform(y)

    # Step 6 - Split into training and testing sets (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Step 7 - Train an XGBoost classifier, with the whole run tracked by MLflow.
    # set_experiment groups all classification runs together in the MLflow UI,
    # separate from regression runs.
    mlflow.set_experiment("Classification")
    with mlflow.start_run():
        model = XGBClassifier(eval_metric="logloss", random_state=42)
        model.fit(X_train, y_train)

        # Step 8 - Make predictions on the test set and calculate metrics
        y_pred = model.predict(X_test)

        accuracy = accuracy_score(y_test, y_pred)
        # average="weighted" handles cases where target has more than 2 classes
        precision = precision_score(y_test, y_pred, average="weighted", zero_division=0)
        recall = recall_score(y_test, y_pred, average="weighted", zero_division=0)
        f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

        # Log everything to MLflow: what we trained, the settings, and how it did.
        # This is what shows up as a "run" in the MLflow dashboard.
        mlflow.log_param("model_type", "XGBClassifier")
        mlflow.log_param("target_column", target_column)
        mlflow.log_param("num_features", X.shape[1])
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("precision", precision)
        mlflow.log_metric("recall", recall)
        mlflow.log_metric("f1_score", f1)
        mlflow.sklearn.log_model(model, "model")

        run_id = mlflow.active_run().info.run_id

    # Step 9 - Compute SHAP feature importance to explain the model's decisions
    feature_importance = get_shap_feature_importance(model, X_test, X.columns)

    # Step 10 - Return results as JSON
    return {
        "status": "success",
        "target_column": target_column,
        "rows_total": len(df),
        "rows_train": len(X_train),
        "rows_test": len(X_test),
        "mlflow_run_id": run_id,
        "metrics": {
            "accuracy": round(accuracy, 4),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1_score": round(f1, 4)
        },
        "feature_importance": feature_importance
    }


@app.post("/train_regression")
async def train_regression(
    file: UploadFile = File(...),
    target_column: str = Form(...)
):
    """
    Trains an XGBoost regression model to predict a numeric value
    (e.g. price, temperature, salary).

    Returns:
    - MAE (Mean Absolute Error): average prediction error in original units
    - RMSE (Root Mean Squared Error): penalizes large errors more
    - R2 score: how well the model explains the variance (1.0 = perfect)
    """
    contents = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(contents))
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read file. Make sure it's a valid CSV.")

    if target_column not in df.columns:
        raise HTTPException(
            status_code=400,
            detail=f"Column '{target_column}' not found. Available columns: {df.columns.tolist()}"
        )

    X = df.drop(columns=[target_column])
    y = df[target_column]

    # Encode categorical feature columns
    for col in X.columns:
        if X[col].dtype == "object":
            X[col] = LabelEncoder().fit_transform(X[col])

    # The target for regression must be numeric - reject if it's text
    if y.dtype == "object":
        raise HTTPException(
            status_code=400,
            detail="Target column must be numeric for regression. Use Classification instead for category targets."
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    mlflow.set_experiment("Regression")
    with mlflow.start_run():
        model = XGBRegressor(random_state=42)
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)

        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)

        mlflow.log_param("model_type", "XGBRegressor")
        mlflow.log_param("target_column", target_column)
        mlflow.log_param("num_features", X.shape[1])
        mlflow.log_metric("mae", mae)
        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("r2_score", r2)
        mlflow.sklearn.log_model(model, "model")

        run_id = mlflow.active_run().info.run_id

    # Compute SHAP feature importance to explain the model's decisions
    feature_importance = get_shap_feature_importance(model, X_test, X.columns)

    return {
        "status": "success",
        "target_column": target_column,
        "rows_total": len(df),
        "rows_train": len(X_train),
        "rows_test": len(X_test),
        "mlflow_run_id": run_id,
        "metrics": {
            "mae": round(float(mae), 4),
            "rmse": round(float(rmse), 4),
            "r2_score": round(float(r2), 4)
        },
        "feature_importance": feature_importance
    }


@app.post("/train_timeseries")
async def train_timeseries(
    file: UploadFile = File(...),
    date_column: str = Form(...),
    value_column: str = Form(...),
    forecast_periods: int = Form(5)
):
    """
    Forecasts future values using an ARIMA time-series model.

    Parameters:
    - date_column: name of the column containing dates
    - value_column: name of the numeric column to forecast (e.g. sales)
    - forecast_periods: how many future steps to predict (default 5)

    Returns:
    - forecasted values for the next N periods
    - basic fit quality info
    """
    contents = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(contents))
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read file. Make sure it's a valid CSV.")

    if date_column not in df.columns or value_column not in df.columns:
        raise HTTPException(
            status_code=400,
            detail=f"Columns not found. Available columns: {df.columns.tolist()}"
        )

    # Sort by date and use the value column as our time series
    df[date_column] = pd.to_datetime(df[date_column])
    df = df.sort_values(date_column)
    series = df[value_column].astype(float)

    if len(series) < 10:
        raise HTTPException(
            status_code=400,
            detail="Need at least 10 rows of data for a meaningful time-series forecast."
        )

    try:
        # order=(1,1,1) is a reasonable general-purpose default:
        # 1 autoregressive term, 1 differencing step, 1 moving-average term
        model = ARIMA(series, order=(1, 1, 1))
        fitted_model = model.fit()
        forecast = fitted_model.forecast(steps=forecast_periods)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Forecasting failed: {str(e)}")

    return {
        "status": "success",
        "value_column": value_column,
        "rows_used": len(series),
        "forecast_periods": forecast_periods,
        "forecast": [round(float(val), 4) for val in forecast]
    }


@app.post("/train_clustering")
async def train_clustering(
    file: UploadFile = File(...),
    n_clusters: int = Form(3)
):
    """
    Groups rows into clusters using KMeans based on all numeric columns.

    Parameters:
    - n_clusters: how many groups to create (default 3)

    Returns:
    - cluster label for each row
    - silhouette score (how well-separated the clusters are, -1 to 1, higher is better)
    """
    contents = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(contents))
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read file. Make sure it's a valid CSV.")

    # Clustering only works on numeric columns - drop any text columns
    numeric_df = df.select_dtypes(include=[np.number])

    if numeric_df.shape[1] < 2:
        raise HTTPException(
            status_code=400,
            detail="Need at least 2 numeric columns for clustering."
        )

    # Scale features so columns with bigger ranges (e.g. income) don't dominate
    # columns with smaller ranges (e.g. age) just because of their scale
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(numeric_df)

    model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = model.fit_predict(scaled_data)

    # Silhouette score needs at least 2 clusters and fewer clusters than rows
    sil_score = silhouette_score(scaled_data, labels) if n_clusters > 1 else None

    return {
        "status": "success",
        "rows_total": len(df),
        "n_clusters": n_clusters,
        "columns_used": numeric_df.columns.tolist(),
        "cluster_labels": labels.tolist(),
        "silhouette_score": round(float(sil_score), 4) if sil_score is not None else None
    }


@app.post("/check_drift")
async def check_drift(
    reference_file: UploadFile = File(...),
    current_file: UploadFile = File(...)
):
    """
    Compares two datasets to detect data drift - i.e. whether the new/incoming
    data ("current") looks statistically different from the original training
    data ("reference"). If it does, a model trained on the reference data may
    no longer perform reliably on the current data, and should be retrained.

    For each shared numeric column, we run a Kolmogorov-Smirnov (K-S) test,
    which compares the two columns' distributions and returns a p-value.
    A low p-value (below 0.05) means it's unlikely the two samples come from
    the same distribution - i.e. that column has drifted. For non-numeric
    (categorical) columns, we instead compare the proportions of each
    category using a Chi-squared test.

    Parameters:
    - reference_file: the original training data (the data the model learned from)
    - current_file: the new data you want to check against it

    Returns:
    - overall summary (how many / what share of columns have drifted)
    - per-column drift details (p-value and drifted true/false for each column)
    """
    # Read both uploaded files into DataFrames
    ref_contents = await reference_file.read()
    cur_contents = await current_file.read()

    try:
        reference_df = pd.read_csv(io.BytesIO(ref_contents))
        current_df = pd.read_csv(io.BytesIO(cur_contents))
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read one of the files. Make sure both are valid CSVs.")

    # Only compare columns that exist in both datasets, so mismatched
    # schemas don't crash the comparison
    shared_columns = [col for col in reference_df.columns if col in current_df.columns]
    if len(shared_columns) == 0:
        raise HTTPException(status_code=400, detail="The two files have no columns in common.")

    drift_threshold = 0.05
    column_results = []

    for col in shared_columns:
        ref_vals = reference_df[col].dropna()
        cur_vals = current_df[col].dropna()

        if len(ref_vals) == 0 or len(cur_vals) == 0:
            continue

        if pd.api.types.is_numeric_dtype(ref_vals) and pd.api.types.is_numeric_dtype(cur_vals):
            # Kolmogorov-Smirnov test: compares the shape of two numeric distributions
            statistic, p_value = stats.ks_2samp(ref_vals, cur_vals)
        else:
            # Chi-squared test: compares category proportions for non-numeric columns.
            # We align both sets of categories so the test can compare like-for-like.
            ref_counts = ref_vals.value_counts()
            cur_counts = cur_vals.value_counts()
            all_categories = sorted(set(ref_counts.index) | set(cur_counts.index))
            ref_aligned = [ref_counts.get(cat, 0) for cat in all_categories]
            cur_aligned = [cur_counts.get(cat, 0) for cat in all_categories]
            try:
                statistic, p_value = stats.chisquare(cur_aligned, f_exp=ref_aligned if sum(ref_aligned) > 0 else None)
            except Exception:
                # Falls back to "no drift detected" if the test can't run
                # (e.g. all-zero expected frequencies)
                p_value = 1.0

        column_results.append({
            "column": col,
            "p_value": round(float(p_value), 6),
            "drifted": bool(p_value < drift_threshold)
        })

    drifted_count = sum(1 for c in column_results if c["drifted"])
    overall_summary = {
        "drifted_column_count": drifted_count,
        "drifted_column_share": round(drifted_count / len(column_results), 4) if column_results else 0.0
    }

    return {
        "status": "success",
        "columns_compared": shared_columns,
        "rows_reference": len(reference_df),
        "rows_current": len(current_df),
        "overall_summary": overall_summary,
        "column_drift": column_results
    }