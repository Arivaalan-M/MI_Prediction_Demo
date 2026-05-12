from sklearn.svm import SVC
from .base_trainer import BaseTrainer


def get_svc_trainer(**kwargs):
    model = SVC(probability=True, **kwargs)
    return BaseTrainer(model=model, model_name="svc")