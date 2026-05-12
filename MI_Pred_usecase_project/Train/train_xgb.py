from xgboost import XGBClassifier
from .base_trainer import BaseTrainer


def get_xgb_trainer(**kwargs):
    model = XGBClassifier(use_label_encoder=False, eval_metric='logloss', **kwargs)
    return BaseTrainer(model=model, model_name="xgb")