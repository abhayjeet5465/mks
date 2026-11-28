"""Global LightGBM, direct multi-horizon. Target = y / scale (clipped at 8); the sample weight carries
the scale, so the L1 loss is an absolute error in units (what WAPE measures)."""
import lightgbm as lgb
import numpy as np

from ..config import LGB_THREADS, SEED
from ..features import to_model_frame

BASE = dict(learning_rate=0.1, num_leaves=63, min_data_in_leaf=100, feature_fraction=0.8,
            bagging_fraction=0.5, bagging_freq=1, lambda_l2=1.0, max_bin=63, num_threads=LGB_THREADS,
            seed=SEED, verbose=-1, cat_smooth=10)
OBJECTIVES = {"p50": dict(objective="l1"), "mean": dict(objective="tweedie", tweedie_variance_power=1.3),
              "p10": dict(objective="quantile", alpha=0.1), "p90": dict(objective="quantile", alpha=0.9)}


def train(df, cats, kind="p50", rounds=300, drop=(), **over):
    X = to_model_frame(df, cats).drop(columns=list(drop), errors="ignore")
    params = {**BASE, **OBJECTIVES[kind], **over}
    ds = lgb.Dataset(X, df.target.to_numpy(), weight=df.weight.to_numpy(), free_raw_data=False)
    return lgb.train(params, ds, num_boost_round=rounds)


def predict(model, df, cats, drop=()):
    X = to_model_frame(df, cats)[model.feature_name()]
    return np.clip(model.predict(X), 0, None) * df.scale.to_numpy()


def contrib(model, df, cats):
    X = to_model_frame(df, cats)[model.feature_name()]
    return model.predict(X, pred_contrib=True), list(X.columns)
