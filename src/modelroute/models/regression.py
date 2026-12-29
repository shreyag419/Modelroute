"""Small, fixed comparison grid. Each estimator outputs eleven continuous values."""
import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

GRID = {
    "quality": [("mean", "constant"), ("ridge", "structural"), ("ridge", "tfidf"),
                ("ridge", "semantic"), ("ridge", "combined"), ("forest", "structural"),
                ("boost", "structural")],
    "cost": [("mean", "constant"), ("ridge", "length"), ("ridge", "structural"),
             ("forest", "structural"), ("boost", "structural"), ("logboost", "structural")]
}


def estimator(kind, feature, cfg):
    if kind == "mean":
        return DummyRegressor(strategy="mean")
    if kind == "ridge":
        model = Ridge(alpha=cfg["ridge_alpha"], solver="lsqr" if feature == "tfidf" else "cholesky")
        return model if feature == "tfidf" else make_pipeline(StandardScaler(), model)
    if kind == "forest":
        return RandomForestRegressor(**cfg["forest"], n_jobs=2, random_state=cfg["seed"])
    if kind not in ("boost", "logboost"):
        raise ValueError(kind)
    model = MultiOutputRegressor(HistGradientBoostingRegressor(
        **cfg["boost"], random_state=cfg["seed"]))
    if kind == "logboost":
        return TransformedTargetRegressor(regressor=model, func=np.log1p, inverse_func=np.expm1)
    return model


def predict(model, x, target):
    y = model.predict(x)
    if not np.isfinite(y).all():
        raise ValueError("Invalid prediction")
    return np.clip(y, 0, 1 if target == "quality" else None)

