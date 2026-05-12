# Train/train_rf.py
from sklearn.ensemble import RandomForestClassifier
from .base_trainer import BaseTrainer


def get_rf_trainer(**kwargs):
    model = RandomForestClassifier(**kwargs)
    return BaseTrainer(model=model, model_name="random_forest")