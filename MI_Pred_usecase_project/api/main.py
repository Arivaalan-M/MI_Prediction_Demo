# api/main.py
from fastapi import FastAPI, UploadFile, File, Form,Query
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
TABLE_NAME = "u_chatbot_itsm"   # your table

app = FastAPI()

def _allowed(filename: str):
    return any(filename.endswith(ext) for ext in ALLOWED_EXTENSIONS)

@app.get("/fetch_snow_data")
def fetch_snow_data(limit: int = 100000):

    url = f"{SERVICENOW_INSTANCE}/api/now/table/{TABLE_NAME}?sysparm_limit={limit}"

    response = requests.get(
        url,
        auth=(SERVICENOW_USER, SERVICENOW_PASS),
        headers={"Accept": "application/json"}
    )

    if response.status_code != 200:
        return {"error": "Failed to fetch data"}

    data = response.json().get("result", [])

    # HANDLE SINGLE RECORD
    if isinstance(data, dict):
        data = [data]
    df = pd.DataFrame(data)

    # FILTER u_ columns
    df = df[[col for col in df.columns if col.startswith("u_")]]

    return df.to_dict(orient="records")
@app.get("/download_artifacts")
async def download_artifacts():
    import zipfile
    import os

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
async def train(file: UploadFile = File(...), target_col: str = Form(...), algos: str = Form("rf"), grid_overrides: str = Form(None)):
    """
    file: csv
    target_col: name of target column in csv
    algos: comma separated names, e.g. 'rf,xgb,svc'
    grid_overrides: optional JSON string with param grids to override config
    """
    if not _allowed(file.filename):
        return JSONResponse({"error": "file type not allowed"}, status_code=400)
    content = await file.read()
    df = pd.read_csv(BytesIO(content))

    if target_col not in df.columns:
        return JSONResponse({"error": f"target '{target_col}' not found in file"}, status_code=400)

    algos_list = [a.strip().lower() for a in algos.split(",") if a.strip()]

    grid_dict = None
    if grid_overrides:
        try:
            import json
            grid_dict = json.loads(grid_overrides)
        except Exception as e:
            return JSONResponse({"error": "grid_overrides must be valid JSON"}, status_code=400)

    results, report_path = train_models_on_embeddings(df, target_col, algos_list, grid_overrides=grid_dict)
    return {"results": results, "report": report_path}

@app.post("/predict")
async def predict(file: UploadFile, model_name: str = Form(...)):
    if not file.filename.endswith(".csv"):
        return JSONResponse({"error": "file type not allowed"}, status_code=400)

    # Read CSV
    content = await file.read()
    df = pd.read_csv(BytesIO(content))

    # Combine columns to a single text (replace with your combine_columns function)
    combined = combine_columns(df, exclude=[])
    texts = combined["text"].tolist()

    # Load embeddings generator
    emb_gen_path = Path(MODEL_DIR) / "embeddings_generator.joblib"
    if emb_gen_path.exists():
        emb_gen = joblib.load(emb_gen_path)
    else:
        emb_gen = EmbeddingsGenerator()  # implement this

    X = emb_gen.encode(texts)

    # Load model
    model_path = Path(MODEL_DIR) / model_name
    if not model_path.exists():
        return JSONResponse({"error": f"model '{model_name}' not found."}, status_code=404)
    model = joblib.load(model_path)

    # Predict
    preds = model.predict(X)
    df["prediction"] = preds

    # Save output to disk
    output_file = Path(REPORT_DIR) / f"predictions_{model_name}.csv"
    df.to_csv(output_file, index=False)

    # Return file path for download
    return FileResponse(output_file, media_type="text/csv", filename=output_file.name)

@app.get("/report/{name}")
async def get_report(name: str):
    p = Path(REPORT_DIR) / f"{name}.pdf"
    if not p.exists():
        return JSONResponse({"error": "report not found"}, status_code=404)
    return FileResponse(p, media_type="application/pdf", filename=p.name)


# =========================================
# 🔮 FORECASTING ENDPOINTS
# =========================================
# @app.post("/train_forecast")
# async def train_forecast(file: UploadFile = File(...)):
# # @app.post("/train_forecast")
# # async def train_forecast(
# #     file: UploadFile = File(...),
# # #     date_col: str = Form("created_date"),
# # #     target_col: str = Form("ticket_count")
# # ):
#     """
#     Train forecasting models
#     """

#     try:

#         if not _allowed(file.filename):
#             return JSONResponse(
#                 {"error": "file type not allowed"},
#                 status_code=400
#             )

#         content = await file.read()

#         df = pd.read_csv(BytesIO(content))

#         # if date_col not in df.columns:
#         #     return JSONResponse(
#         #         {"error": f"date column '{date_col}' not found"},
#         #         status_code=400
#         #     )

#         # TRAIN FORECAST MODELS
#         trainer = ForecastTrainer()

#         # results = trainer.train_all_models(
#         #     df,
#         #     date_col=date_col,
#         #     target_col=target_col
#         # )
#         results = trainer.train_all_models(df)
#         # SAVE MODELS
#         trainer.save_models()

#         summary = trainer.get_summary()

#         return {
#             "status": "success",
#             "message": "Forecast models trained successfully",
#             "best_model": summary["best_model"],
#             "metrics": summary["metrics"],
#             "all_models": summary["all_models"]
#         }

#     except Exception as e:

#         print(f"❌ Forecast training error: {e}")

#         return JSONResponse(
#             {"error": str(e)},
#             status_code=500
#         )


# @app.post("/forecast_tickets")
# async def forecast_tickets(
#     forecast_days: int = 7,
#     confidence_level: int = 85,
#     aggregation: str = "daily"
# ):
#     """
#     Generate future ticket forecast
#     """

#     try:

#         predictor = ForecastPredictor()

#         # GENERATE FORECAST
#         forecast_df = predictor.forecast(
#             periods=forecast_days,
#             confidence_level=confidence_level / 100
#         )

#         # CHECK EMPTY
#         if forecast_df is None or forecast_df.empty:
#             return JSONResponse(
#                 {"error": "Forecast generation failed"},
#                 status_code=500
#             )

#         # CONVERT TYPES
#         forecast_df = forecast_df.astype({
#             "forecast_value": int,
#             "lower_bound": int,
#             "upper_bound": int,
#             "confidence": float
#         })

#         # FORECAST RESULTS
#         forecast_results = forecast_df.to_dict(orient="records")

#         # TOTAL FORECAST
#         total_forecast = int(
#             forecast_df["forecast_value"].sum()
#         )

#         # RISK INDICATORS
#         risk_indicators = [
#             {
#                 "metric": "High Risk Period",
#                 "value": f"Day {int(forecast_df['forecast_value'].argmax()) + 1}",
#                 "severity": "High"
#             },
#             {
#                 "metric": "Average Daily Tickets",
#                 "value": f"{float(forecast_df['forecast_value'].mean()):.1f}",
#                 "severity": "Medium"
#             },
#             {
#                 "metric": "Peak Load",
#                 "value": str(
#                     int(forecast_df['forecast_value'].max())
#                 ),
#                 "severity": "High"
#             }
#         ]

#         # RECOMMENDATIONS
#         recommendations = [
#             "📊 Allocate additional resources during high-risk periods",
#             "🤖 Increase chatbot availability during peak days",
#             "📱 Configure proactive incident alerts",
#             "🛠️ Schedule maintenance during low-volume periods"
#         ]

#         return {
#             "status": "success",
#             "total_forecast": total_forecast,
#             "forecast_results": forecast_results,
#             "risk_indicators": risk_indicators,
#             "recommendations": recommendations,
#             "confidence_level": confidence_level
#         }

#     except Exception as e:

#         print(f"❌ Forecast error: {e}")

#         return JSONResponse(
#             {"error": str(e)},
#             status_code=500
#         )


# @app.get("/download_forecast_csv")
# async def download_forecast_csv():

#     """
#     Download forecast as CSV
#     """

#     try:

#         predictor = ForecastPredictor()

#         forecast_df = predictor.forecast(periods=7)

#         output_file = Path(REPORT_DIR) / "forecast_report.csv"

#         output_file.parent.mkdir(
#             parents=True,
#             exist_ok=True
#         )

#         forecast_df.to_csv(output_file, index=False)

#         return FileResponse(
#             output_file,
#             media_type="text/csv",
#             filename="forecast_report.csv"
#         )

#     except Exception as e:

#         return JSONResponse(
#             {"error": str(e)},
#             status_code=500
#         )


# @app.get("/download_forecast_pdf")
# async def download_forecast_pdf():

#     """
#     Download forecast PDF
#     """

#     try:

#         predictor = ForecastPredictor()

#         forecast_df = predictor.forecast(periods=7)

#         return {
#             "status": "success",
#             "message": "PDF generation placeholder",
#             "data": forecast_df.to_dict(orient="records")
#         }

#     except Exception as e:

#         return JSONResponse(
#             {"error": str(e)},
#             status_code=500
#         )


# =====================================================
# AI INSIGHTS API
# =====================================================

@app.get("/get_insights")
async def get_insights():

    try:

        url = f"{SERVICENOW_INSTANCE}/api/now/table/{SERVICENOW_TABLE}"

        params = {
            "sysparm_query": "u_ai_ml_predict=yes",
            "sysparm_limit": 10000,
            "sysparm_fields": "category,subcategory,short_description",
            "sysparm_display_value": "true"
        }

        resp = requests.get(
            url,
            auth=(SERVICENOW_USER, SERVICENOW_PASS),
            headers={"Accept": "application/json"},
            params=params
        )

        if resp.status_code != 200:
            return jsonify({
                "error": "Failed to fetch MI tickets"
            }), 500

        data = resp.json().get("result", [])

        if not data:
            return jsonify({
                "message": "No MI tickets found",
                "total_mi": 0,
                "top_category": "N/A",
                "top_subcategory": "N/A",
                "category_distribution": [],
                "subcategory_distribution": []
            })

        df = pd.DataFrame(data)

        # Fill nulls
        df["category"] = df["category"].fillna("Unknown")
        df["subcategory"] = df["subcategory"].fillna("Unknown")

        # Category counts
        category_counts = (
            df["category"]
            .value_counts()
            .reset_index()
        )

        category_counts.columns = ["category", "count"]

        # Subcategory counts
        subcategory_counts = (
            df["subcategory"]
            .value_counts()
            .reset_index()
        )

        subcategory_counts.columns = ["subcategory", "count"]

        top_category = category_counts.iloc[0]["category"]
        top_subcategory = subcategory_counts.iloc[0]["subcategory"]

        return jsonify({

            "total_mi": len(df),

            "top_category": top_category,

            "top_subcategory": top_subcategory,

            "category_distribution":
                category_counts.to_dict(orient="records"),

            "subcategory_distribution":
                subcategory_counts.to_dict(orient="records")

        })

    except Exception as e:

        return jsonify({
            "error": str(e)
        }), 500