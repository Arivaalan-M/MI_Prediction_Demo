import streamlit as st
import pandas as pd
import requests
from pathlib import Path
from io import BytesIO
def run_training_ui():
    # Config (use env variables ideally)
    SN_INSTANCE = "https://dev371802.service-now.com/"
    TABLE_NAME = "u_new_syn_mi_data"
    USER = "admin"
    PWD = "Tuph@KKM7f^6"
    API_BASE = "http://127.0.0.1:8000"

    st.title("MI Prediction — Training & Inference")

    mode = st.radio("Mode", ["Training", "Inference"])

    if mode == "Training":

        data_source = st.radio(
            "Select Data Source",
            ["Upload CSV", "Fetch from ServiceNow"]
        )

        df = None  

        # OPTION 1: CSV UPLOAD
       
        if data_source == "Upload CSV":
            st.header("Upload training CSV")

            uploaded = st.file_uploader("Training CSV", type=["csv"])

            if uploaded:
                file_bytes = uploaded.getvalue()

                st.session_state["train_file"] = file_bytes
                st.session_state["csv_df"] = pd.read_csv(BytesIO(file_bytes))  # ✅ STORE DF
                st.session_state.pop("training_results", None)
            df = st.session_state.get("csv_df")
    
        # OPTION 2: FETCH FROM SERVICENOW
        
        if data_source == "Fetch from ServiceNow":
            HEADERS = {
                "Accept": "application/json",
                "Content-Type": "application/json"
            }
            st.header("Fetch Data from ServiceNow")

            if st.button("Fetch Data"):
                with st.spinner("Fetching data from ServiceNow..."):
                    try:
                        url = f"{SN_INSTANCE}/api/now/table/{TABLE_NAME}"
                        
                        params = {
                            "sysparm_limit": 200
                        }

                        resp = requests.get(
                            url,
                            auth=(USER, PWD),
                            headers=HEADERS,
                            params=params
                        )

                        if resp.status_code == 200:
                            # st.write(resp.status_code)
                            # st.json(resp.json())
                            data = resp.json().get("result", [])
                            df = pd.DataFrame(data)

                            st.session_state["snow_df"] = df
                            st.session_state.pop("training_results", None)

                            st.success(f"Fetched {len(df)} records ✅")

                        else:
                            st.error(f"Failed: {resp.status_code}")
                            st.write(resp.text)  # show actual error

                    except Exception as e:
                        st.error(f"Error: {str(e)}")

            df = st.session_state.get("snow_df")

        # COMMON DATA PROCESSING

        if df is not None:

            # st.success("Data ready ✅")
            st.dataframe(df.head())

            cols = df.columns.tolist()
            target_col = st.selectbox("Select target column", cols)

            algos = st.multiselect(
                "Select algorithms to train",
                ["rf", "xgb", "svc"],
                default=["rf"]
            )

            grid_overrides = st.text_area("Grid overrides (JSON)", value="")

            #  TRAIN BUTTON
            if st.button("Start training"):

                # Convert df → CSV bytes
                csv_bytes = df.to_csv(index=False).encode()

                files = {"file": ("train.csv", csv_bytes)}

                data = {
                    "target_col": target_col,
                    "algos": ",".join(algos)
                }

                if grid_overrides.strip():
                    data["grid_overrides"] = grid_overrides

                with st.spinner("Training..."):
                    resp = requests.post(
                        f"{API_BASE}/train",
                        files=files,
                        data=data,
                        timeout=600
                    )

                if resp.status_code == 200:
                    st.success("Training finished 🎉")
                    st.session_state["training_results"] = resp.json()
                else:
                    st.error(resp.text)

        # DISPLAY RESULTS (PERSISTENT)
       
        stored_results = st.session_state.get("training_results")

        if stored_results:
            results = stored_results.get("results", {})

            table_data = []
            for model_name, model_info in results.items():
                metrics = model_info.get("metrics", {})

                table_data.append({
                    "Model": model_name,
                    "Accuracy": metrics.get("accuracy"),
                    "Precision": metrics.get("precision"),
                    "Recall": metrics.get("recall"),
                    "F1 Score": metrics.get("f1"),
                    "ROC AUC": metrics.get("roc_auc"),
                    "CV Score": model_info.get("cv_best_score")
                })

            st.subheader("📊 Model Performance")
            st.dataframe(pd.DataFrame(table_data))

            # Download buttons
            col1, col2 = st.columns(2)

            with col1:
                try:
                    r = requests.get(f"{API_BASE}/report/training_report")
                    if r.status_code == 200:
                        st.download_button(
                            "📄 Download Report",
                            r.content,
                            file_name="training_report.pdf"
                        )
                except:
                    pass

            with col2:
                try:
                    zip_resp = requests.get(f"{API_BASE}/download_artifacts")
                    if zip_resp.status_code == 200:
                        st.download_button(
                            "📦 Download Artifacts",
                            zip_resp.content,
                            file_name="artifacts.zip"
                        )
                except:
                    pass

    # 🔹 INFERENCE
    
    else:
        st.header("Upload Test CSV")

        test_file = st.file_uploader("Test CSV", type=["csv"])

        default_model_dir = Path("models")
        project_model_dir = Path(__file__).resolve().parent.parent / "models"
        model_files = []

        if default_model_dir.exists():
            model_files = [f.name for f in default_model_dir.glob("*.joblib")]

        if not model_files and project_model_dir.exists():
            model_files = [f.name for f in project_model_dir.glob("*.joblib")]

        if not model_files:
            st.warning(
                f"No trained model files found. Place .joblib models in {project_model_dir} or {default_model_dir}."
            )

        model_name = st.selectbox("Select trained model", model_files)

        if test_file and model_name:
            df = pd.read_csv(test_file)
            st.dataframe(df.head())

            if st.button("Run prediction"):
                files = {"file": ("test.csv", test_file.getvalue())}
                data = {"model_name": model_name}

                with st.spinner("Predicting..."):
                    resp = requests.post(f"{API_BASE}/predict", files=files, data=data)

                if resp.status_code == 200:
                    st.success("Prediction complete ✅")

                    st.download_button(
                        "⬇️ Download Predictions",
                        resp.content,
                        file_name="predictions.csv"
                    )
                else:
                    st.error(resp.text)