import joblib
import numpy as np
from pathlib import Path
from Train.base_trainer import BaseTrainer
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from Preprocessing.preprocessing import combine_columns, EmbeddingsGenerator
from Config.config import GRID, TRAINING_CFG, MODEL_DIR
from Evaluation.evaluate import evaluate_model_metrics
from Evaluation.report import generate_pdf_report
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import shutil
from pathlib import Path

def clean_old_artifacts():
    folders = ["models", "results"]

    for folder in folders:
        path = Path(folder)
        if path.exists():
            shutil.rmtree(path)   # delete folder
        path.mkdir(parents=True, exist_ok=True)  # recreate

def _get_estimator_by_name(name):
    name = name.lower()
    if name == "rf":
        return RandomForestClassifier(random_state=TRAINING_CFG.get("random_state", 42))
    if name == "xgb":
        return XGBClassifier(
            use_label_encoder=False,
            eval_metric="logloss",
            random_state=TRAINING_CFG.get("random_state", 42)
        )
    if name == "svc":
        return SVC(probability=True, random_state=TRAINING_CFG.get("random_state", 42))
    if name == "mlp":
        return MLPClassifier(max_iter=500, random_state=TRAINING_CFG.get("random_state", 42))
    raise ValueError(f"Unknown estimator: {name}")


def train_models_on_embeddings(
    df: pd.DataFrame,
    target_col: str,
    algos: list,
    grid_overrides: dict = None,
    save_preprocessor: bool = True,
    save_test_path: str = str(Path(MODEL_DIR) / "test_split.csv"),
):
    """
    df: full dataframe (training)
    target_col: name of target
    algos: list of algorithm keys like ['rf','xgb','svc','mlp']
    grid_overrides: optional dict to override GRID for quick tests
    """
    # ADD THIS LINE HERE (FIRST LINE)
    clean_old_artifacts()
    # 1. combine columns into text and generate embeddings
    exclude = [target_col]
    combined = combine_columns(df, exclude=exclude, text_col="text")

    # Encode labels if not numeric
    if not pd.api.types.is_numeric_dtype(df[target_col]):
        le = LabelEncoder()
        df[target_col] = le.fit_transform(df[target_col])

    y = df[target_col].astype(int).values
    print("unique values in y:", np.unique(y))
    texts = combined["text"].tolist()

    emb_gen = EmbeddingsGenerator()
    X = emb_gen.encode(texts)

    # ---- Step 2: upfront split ----
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=TRAINING_CFG.get("random_state", 42),
    )

    # Save test split for later predictions
    test_df = pd.DataFrame(X_test)
    test_df["target"] = y_test
    test_df.to_csv(save_test_path, index=False)

    results = {}
    # ---- Step 3: train + evaluate each algo ----
    for algo in algos:
        algo = algo.lower()
        estimator = _get_estimator_by_name(algo)
        trainer = BaseTrainer(estimator, name=algo)

        # Get hyperparameters
        param_grid = (
            grid_overrides.get(algo)
            if grid_overrides and algo in grid_overrides
            else GRID.get(algo, {})
        )
        if not param_grid:
            param_grid = {}

        # Fix "None" strings -> Python None
        for param, values in param_grid.items():
            param_grid[param] = [None if v == "None" else v for v in values]

        # ---- Step 4: GridSearchCV on train only ----
        gs = trainer.run_grid_search(
            X_train,
            y_train,
            param_grid,
            cv=TRAINING_CFG.get("cv"),
            scoring=TRAINING_CFG.get("scoring"),
            n_jobs=TRAINING_CFG.get("n_jobs"),
        )

        best = gs.best_estimator_
        model_path = trainer.save_model(best)

        # ---- Step 5: Evaluate on test split ----
        preds = best.predict(X_test)
        probs = BaseTrainer.predict_proba_safe(best, X_test)
        metrics = evaluate_model_metrics(y_test, preds, probs, prefix=algo)

        results[algo] = {
            "best_params": gs.best_params_,
            "cv_best_score": gs.best_score_,
            "model_path": str(model_path),
            "metrics": metrics,
        }

    # Optionally save the embeddings generator
    if save_preprocessor:
        joblib.dump(emb_gen, Path(MODEL_DIR) / "embeddings_generator.joblib")

    # Generate combined PDF report
    report_path = generate_pdf_report(df, target_col, results, report_name="training_report")

    return results, str(report_path)
