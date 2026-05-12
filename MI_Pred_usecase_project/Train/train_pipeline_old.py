# Train/train_pipeline.py
import joblib
import numpy as np
from pathlib import Path
from Train.base_trainer import BaseTrainer
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.svm import SVC
from Preprocessing.preprocessing import combine_columns, EmbeddingsGenerator
from Config.config import GRID, TRAINING_CFG, MODEL_DIR
from Evaluation.evaluate import evaluate_model_metrics
from Evaluation.report import generate_pdf_report
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier


def _get_estimator_by_name(name):
    name = name.lower()
    if name == "rf":
        return RandomForestClassifier(random_state=TRAINING_CFG.get("random_state", 42))
    if name == "xgb":
        return XGBClassifier(use_label_encoder=False, eval_metric="logloss", random_state=TRAINING_CFG.get("random_state", 42))
    if name == "svc":
        return SVC(probability=True, random_state=TRAINING_CFG.get("random_state", 42))
    raise ValueError(f"Unknown estimator: {name}")

def train_models_on_embeddings(df: pd.DataFrame, target_col: str, algos: list, grid_overrides: dict = None, save_preprocessor: bool = True):
    """
    df: full dataframe (training)
    target_col: name of target
    algos: list of algorithm keys like ['rf','xgb','svc']
    grid_overrides: optional dict to override GRID for quick tests
    """
    # 1. combine columns into text and generate embeddings
    exclude = [target_col]
    combined = combine_columns(df, exclude=exclude, text_col="text")
    # If target is not numeric, encode it
    if not pd.api.types.is_numeric_dtype(df[target_col]):
        le = LabelEncoder()
        df[target_col] = le.fit_transform(df[target_col])

    y = df[target_col].astype(int).values
    print("unique values in y:", np.unique(y))
    texts = combined["text"].tolist()

    emb_gen = EmbeddingsGenerator()
    X = emb_gen.encode(texts)
    # emb_path = emb_gen.save_embeddings(X, name="train_embeddings") # saved for reuse


    results = {}
    for algo in algos:
        algo = algo.lower()
        estimator = _get_estimator_by_name(algo)
        trainer = BaseTrainer(estimator, name=algo)
        param_grid = (grid_overrides.get(algo) if grid_overrides and algo in grid_overrides else GRID.get(algo, {}))
        if not param_grid:
            # small default to ensure at least one fit
            param_grid = {}
        # ---- Fix "None" strings ----
        for param, values in param_grid.items():
            param_grid[param] = [None if v == "None" else v for v in values]
        # If grid empty, still fit single estimator via GridSearchCV with empty grid to keep interface
        gs = trainer.run_grid_search(X, y, param_grid if param_grid else {}, cv=TRAINING_CFG.get("cv"), scoring=TRAINING_CFG.get("scoring"), n_jobs=TRAINING_CFG.get("n_jobs"))
        best = gs.best_estimator_
        model_path = trainer.save_model(best)
        # Evaluate on held-out split for sanity (train_test_split)
        # train_df, test_df = train_test_split(X, y, test_size=0.2, stratify=y, random_state=32)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=TRAINING_CFG.get("random_state"))
        preds = best.predict(X_test)
        probs = BaseTrainer.predict_proba_safe(best, X_test)
        metrics = evaluate_model_metrics(y_test, preds, probs, prefix=algo)
        results[algo] = {
            "best_params": gs.best_params_,
            "cv_best_score": gs.best_score_,
            "model_path": str(model_path),
            "metrics": metrics
        }

    # Optionally save the embeddings generator (not necessary but helpful)
    joblib.dump(emb_gen, Path(MODEL_DIR) / "embeddings_generator.joblib")
    #Saving Test file
    # test_df.to_csv(Path(MODEL_DIR) /"Test_file.csv",index=False)
    # Generate combined PDF report
    report_path = generate_pdf_report(df, target_col, results, report_name="training_report")
    return results, str(report_path)
