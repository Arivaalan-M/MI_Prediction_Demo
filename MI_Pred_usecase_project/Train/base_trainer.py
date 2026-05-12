# Train/base_trainer.py
from sklearn.model_selection import StratifiedKFold, GridSearchCV, train_test_split
from sklearn.metrics import (accuracy_score, classification_report,
                             roc_auc_score, roc_curve, confusion_matrix)
from pathlib import Path
import joblib
from Config.config import MODEL_DIR, TRAINING_CFG
import numpy as np
import datetime

class BaseTrainer:
    def __init__(self, estimator, name: str):
        self.estimator = estimator
        self.name = name

    def run_grid_search(self, X, y, param_grid, cv=None, scoring=None, n_jobs=None, verbose=2, random_state=42):
        """Perform GridSearchCV and return best_estimator_, cv_results_, best_params_."""
        cv = cv or TRAINING_CFG.get("cv", 5)
        scoring = scoring or TRAINING_CFG.get("scoring", "roc_auc")
        n_jobs = n_jobs if n_jobs is not None else TRAINING_CFG.get("n_jobs", -1)

        # Use StratifiedKFold
        skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)
        gs = GridSearchCV(
            self.estimator, param_grid=param_grid, cv=skf,
            scoring=scoring, n_jobs=n_jobs, verbose=1, refit=True
        )

        # gs = GridSearchCV(self.estimator, param_grid=param_grid, cv=skf, scoring=scoring, n_jobs=n_jobs, verbose=verbose, refit=True)
        gs.fit(X, y)
        return gs

    def save_model(self, model, suffix: str = ""):
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{self.name}{('_' + suffix) if suffix else ''}_{timestamp}.joblib"
        path = Path(MODEL_DIR) / filename
        joblib.dump(model, path)
        return path

    @staticmethod
    def predict_proba_safe(model, X):
        """Return predicted probabilities for positive class when available, else None."""
        try:
            probs = model.predict_proba(X)
            # if binary, second column is positive class
            if probs.shape[1] >= 2:
                return probs[:, 1]
            return probs[:, 0]
        except Exception:
            return None
