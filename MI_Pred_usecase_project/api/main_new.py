# api/main.py
from fastapi import FastAPI, UploadFile, File, Form, Query
from fastapi.responses import FileResponse, JSONResponse
import pandas as pd
from io import BytesIO
from pathlib import Path
import joblib
from Config.config import MODEL_DIR, REPORT_DIR, ALLOWED_EXTENSIONS
from Preprocessing.preprocessing import combine_columns, EmbeddingsGenerator
from Train.train_pipeline import train_models_on_embeddings
from Train.train_forecast import ForecastTrainer, ForecastPredictor
import zipfile
import os
from datetime import datetime
import requests


SERVICENOW_INSTANCE = "https://dev371802.service-now.com/"
SERVICENOW_USER = "admin"
SERVICENOW_PASS = "Tuph@KKM7f^6"
TABLE_NAME = "u_chatbot_itsm"

app = FastAPI()


def _allowed(filename: str):
    return any(filename.endswith(ext) for ext in ALLOWED_EXTENSIONS)


@app.get("/fetch_snow_data")
def fetch_snow_data(limit: int = 100):

    url = f"{SERVICENOW_INSTANCE}/api/now/table/{TABLE_NAME}?sysparm_limit={limit}"

    response = requests.get(
        url,
        auth=(SERVICENOW_USER, SERVICENOW_PASS),
        headers={"Accept": "application/json"}
    )

    if response.status_code != 200:
        return {"error": "Failed to fetch data"}

    data = response.json().get("result", [])

    if isinstance(data, dict):
        data = [data]

    df = pd.DataFrame(data)
    df = df[[col for col in df.columns if col.startswith("u_")]]

    return df.to_dict(orient="records")


@app.get("/download_artifacts")
async def download_artifacts():

    zip_path = "artifacts.zip"
    folders = ["models", "results"]

    with zipfile.ZipFile(zip_path, 'w') as zipf:
        for folder in folders:
            if os.path.exists(folder):
                for root, dirs, files in os.walk(folder):
                    for file in files:
                        full_path = os.path.join(root, file)
                        zipf.write(full_path, arcname=full_path)

    if os.path.exists(zip_path):
        return FileResponse(zip_path, media_type="application/zip", filename="artifacts.zip")

    return JSONResponse({"error": "Artifacts not found"}, status_code=404)


@app.post("/train")
async def train(
    file: UploadFile = File(...),
    target_col: str = Form(...),
    algos: str = Form("rf"),
    grid_overrides: str = Form(None)
):
    if not _allowed(file.filename):
        return JSONResponse({"error": "file type not allowed"}, status_code=400)

    content = await file.read()
    df = pd.read_csv(BytesIO(content))

    if target_col not in df.columns:
        return JSONResponse(
            {"error": f"target '{target_col}' not found in file"},
            status_code=400
        )

    algos_list = [a.strip().lower() for a in algos.split(",") if a.strip()]

    grid_dict = None
    if grid_overrides:
        try:
            import json
            grid_dict = json.loads(grid_overrides)
        except Exception as e:
            return JSONResponse(
                {"error": "grid_overrides must be valid JSON"},
                status_code=400
            )

    results, report_path = train_models_on_embeddings(
        df, target_col, algos_list, grid_overrides=grid_dict
    )
    return {"results": results, "report": report_path}


@app.post("/predict")
async def predict(file: UploadFile, model_name: str = Form(...)):

    if not file.filename.endswith(".csv"):
        return JSONResponse({"error": "file type not allowed"}, status_code=400)

    content = await file.read()
    df = pd.read_csv(BytesIO(content))

    combined = combine_columns(df, exclude=[])
    texts = combined["text"].tolist()

    emb_gen_path = Path(MODEL_DIR) / "embeddings_generator.joblib"
    if emb_gen_path.exists():
        emb_gen = joblib.load(emb_gen_path)
    else:
        emb_gen = EmbeddingsGenerator()

    X = emb_gen.encode(texts)

    model_path = Path(MODEL_DIR) / model_name
    if not model_path.exists():
        return JSONResponse(
            {"error": f"model '{model_name}' not found."},
            status_code=404
        )

    model = joblib.load(model_path)
    preds = model.predict(X)
    df["prediction"] = preds

    output_file = Path(REPORT_DIR) / f"predictions_{model_name}.csv"
    df.to_csv(output_file, index=False)

    return FileResponse(output_file, media_type="text/csv", filename=output_file.name)


@app.get("/report/{name}")
async def get_report(name: str):
    p = Path(REPORT_DIR) / f"{name}.pdf"
    if not p.exists():
        return JSONResponse({"error": "report not found"}, status_code=404)
    return FileResponse(p, media_type="application/pdf", filename=p.name)


# =========================================
# FORECASTING ENDPOINTS
# =========================================

@app.post("/train_forecast")
async def train_forecast(
    file: UploadFile = File(...),
    aggregation: str = Form("daily")
):
    """Train forecasting models"""

    try:

        if not _allowed(file.filename):
            return JSONResponse(
                {"error": "file type not allowed"},
                status_code=400
            )

        content = await file.read()
        df = pd.read_csv(BytesIO(content))

        trainer = ForecastTrainer()

        results = trainer.train_all_models(
            df,
            aggregation_level=aggregation
        )

        trainer.save_models()
        summary = trainer.get_summary()

        return {
            "status": "success",
            "message": "Forecast models trained successfully",
            "best_model": summary["best_model"],
            "metrics": summary["metrics"],
            "all_models": summary["all_models"]
        }

    except Exception as e:
        print(f"❌ Forecast training error: {e}")
        return JSONResponse({"error": str(e)}, status_code=500)


@app.post("/forecast_tickets")
async def forecast_tickets(
    forecast_days: int = 7,
    confidence_level: int = 85,
    aggregation: str = "daily"
):
    """Generate future ticket forecast"""

    try:

        print(f"📥 forecast_tickets called")
        print(f"   forecast_days    = {forecast_days}")
        print(f"   confidence_level = {confidence_level}")
        print(f"   aggregation      = {aggregation}")

        # =====================================================
        # CRITICAL: Pass aggregation_level here
        # so ForecastPredictor uses it and does NOT
        # overwrite it from metadata
        # =====================================================
        predictor = ForecastPredictor(aggregation_level=aggregation)

        forecast_df = predictor.forecast(
            periods=forecast_days,
            confidence_level=confidence_level / 100
        )

        if forecast_df is None or forecast_df.empty:
            return JSONResponse(
                {"error": "Forecast generation failed"},
                status_code=500
            )

        forecast_df = forecast_df.astype({
            "forecast_value": int,
            "lower_bound": int,
            "upper_bound": int,
            "confidence": float
        })

        forecast_results = forecast_df.to_dict(orient="records")

        total_forecast = int(forecast_df["forecast_value"].sum())

        risk_indicators = [
            {
                "metric": "High Risk Period",
                "value": f"Period {int(forecast_df['forecast_value'].argmax()) + 1}",
                "severity": "High"
            },
            {
                "metric": "Average Tickets",
                "value": f"{float(forecast_df['forecast_value'].mean()):.1f}",
                "severity": "Medium"
            },
            {
                "metric": "Peak Load",
                "value": str(int(forecast_df['forecast_value'].max())),
                "severity": "High"
            }
        ]

        recommendations = [
            "📊 Allocate additional resources during high-risk periods",
            "🤖 Increase chatbot availability during peak days",
            "📱 Configure proactive incident alerts",
            "🛠️ Schedule maintenance during low-volume periods"
        ]

        return {
            "status": "success",
            "total_forecast": total_forecast,
            "forecast_results": forecast_results,
            "risk_indicators": risk_indicators,
            "recommendations": recommendations,
            "confidence_level": confidence_level
        }

    except Exception as e:
        print(f"❌ Forecast error: {e}")
        return JSONResponse({"error": str(e)}, status_code=500)


@app.get("/download_forecast_csv")
async def download_forecast_csv(
    forecast_days: int = 7,
    aggregation: str = "daily"
):
    """Download forecast as CSV"""

    try:

        predictor = ForecastPredictor(aggregation_level=aggregation)

        forecast_df = predictor.forecast(periods=forecast_days)

        output_file = Path(REPORT_DIR) / "forecast_report.csv"
        output_file.parent.mkdir(parents=True, exist_ok=True)
        forecast_df.to_csv(output_file, index=False)

        return FileResponse(
            output_file,
            media_type="text/csv",
            filename="forecast_report.csv"
        )

    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@app.get("/download_forecast_pdf")
async def download_forecast_pdf(
    forecast_days: int = 7,
    aggregation: str = "daily"
):
    """Download forecast PDF"""

    try:

        predictor = ForecastPredictor(aggregation_level=aggregation)

        forecast_df = predictor.forecast(periods=forecast_days)

        return {
            "status": "success",
            "message": "PDF generation placeholder",
            "data": forecast_df.to_dict(orient="records")
        }

    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)
