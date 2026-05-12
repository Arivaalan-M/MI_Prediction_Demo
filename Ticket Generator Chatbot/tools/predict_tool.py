import pandas as pd
import numpy as np
import joblib
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import LabelEncoder

MODEL_PATH = "SVC.joblib"

def predict_mi_tool(df: pd.DataFrame):

    df_copy = df[["description"]].copy()

    # Embeddings
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    text_embeddings = embedder.encode(
        df_copy["description"].tolist(),
        show_progress_bar=False
    )


    # Load model
    model = joblib.load(MODEL_PATH)

    # Predict
    df["prediction"] = model.predict(text_embeddings)
    return df