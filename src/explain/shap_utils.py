"""SHAP helpers for FraudLens (Member 3).

IMPORTANT LIMITATION: the final model is
    CalibratedClassifierCV(FrozenEstimator(Pipeline[prep, clf]), method="isotonic").
SHAP's TreeExplainer explains the inner XGBoost, i.e. the RAW log-odds score,
NOT the isotonic-calibrated probability. The two are monotonically related
(a higher raw score gives an equal or higher calibrated probability), so the
ranking of the reasons is meaningful, but SHAP values are NOT percentage points.
Features V1..V28 are anonymous PCA components: we never interpret them.
"""
import numpy as np
import pandas as pd
import shap


def unwrap(model):
    """Return (prep, clf) from the calibrated final model."""
    cal = model.calibrated_classifiers_[0]
    est = cal.estimator
    est = getattr(est, "estimator", est)          # FrozenEstimator -> Pipeline
    prep, clf = est.named_steps["prep"], est.named_steps["clf"]
    return prep, clf


def feature_names(prep, n_cols):
    try:
        names = [str(n).split("__")[-1] for n in prep.get_feature_names_out()]
        if len(names) == n_cols:
            return names
    except Exception:
        pass
    return [f"f{i}" for i in range(n_cols)]


class Explainer:
    def __init__(self, model):
        self.model = model
        self.prep, self.clf = unwrap(model)
        self.exp = shap.TreeExplainer(self.clf)

    def transform(self, X):
        Z = self.prep.transform(X)
        Z = Z.toarray() if hasattr(Z, "toarray") else np.asarray(Z)
        names = feature_names(self.prep, Z.shape[1])
        return pd.DataFrame(Z, columns=names, index=X.index)

    def explain(self, X):
        """shap.Explanation on the transformed features (raw log-odds)."""
        Z = self.transform(X)
        sv = self.exp(Z)
        if sv.values.ndim == 3:                    # (n, f, classes) -> positive class
            sv = sv[..., 1]
        return sv

    def top_reasons(self, X_one, k=5):
        """Top-k features (by |SHAP|) for ONE row, as a DataFrame."""
        sv = self.explain(X_one)
        vals, data, names = sv.values[0], sv.data[0], sv.feature_names
        order = np.argsort(-np.abs(vals))[:k]
        return pd.DataFrame({
            "feature": [names[i] for i in order],
            "value": [float(data[i]) for i in order],
            "shap_logodds": [float(vals[i]) for i in order],
            "effect": ["pushes toward FRAUD" if vals[i] > 0 else "pushes toward LEGITIMATE" for i in order],
        })
