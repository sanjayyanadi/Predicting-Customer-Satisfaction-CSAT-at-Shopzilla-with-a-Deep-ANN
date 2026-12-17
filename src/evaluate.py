import numpy as np
from sklearn.metrics import (accuracy_score, f1_score, cohen_kappa_score, mean_absolute_error,
                             mean_squared_error, roc_auc_score, recall_score, precision_score)


def expected_score(p):
    return p @ np.arange(1, 6)


def metrics(y, p):
    """y: classes 0..4, p: (n,5) probabilities."""
    pred = p.argmax(1)
    es = expected_score(p)
    dis_true = (y <= 1).astype(int)                   # CSAT 1-2 = dissatisfied
    dis_score = p[:, :2].sum(1)
    median_pred = (np.cumsum(p, axis=1) >= 0.5).argmax(1) + 1      # median of the predictive distribution
    return {
        "accuracy": accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro"),
        "weighted_f1": f1_score(y, pred, average="weighted"),
        "qwk": cohen_kappa_score(y, pred, weights="quadratic"),
        "mae_expected": mean_absolute_error(y + 1, es),      # MAE of the mean prediction (not optimal on skewed data)
        "mae_median": mean_absolute_error(y + 1, median_pred),  # MAE of the median prediction (MAE-optimal)
        "rmse": mean_squared_error(y + 1, es) ** 0.5,
        "auc_ovr": roc_auc_score(y, p, multi_class="ovr", average="macro"),
        "auc_dissatisfied": roc_auc_score(dis_true, dis_score),
    }


def prior_correct(p, w):
    """Undo the class-weighting applied during training (logit/prior adjustment).
    Gives calibrated probabilities -> use for expected CSAT, MAE, RMSE."""
    q = p / w
    return q / q.sum(1, keepdims=True)


def metrics_both(y, p, w):
    """'balanced' = raw class-weighted output (good for class decisions / flagging);
    'calibrated' = prior-corrected output (good for expected score)."""
    return {"balanced": metrics(y, p), "calibrated": metrics(y, prior_correct(p, w))}
