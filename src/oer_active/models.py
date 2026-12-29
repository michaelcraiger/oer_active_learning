"""Regression models and leave-one-out validation."""

import warnings
from dataclasses import dataclass

import numpy as np
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel
from sklearn.kernel_ridge import KernelRidge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

BOUNDS = (1e-3, 1e3)


@dataclass
class Validation:
    predicted: np.ndarray
    actual: np.ndarray
    std: np.ndarray | None

    @property
    def mae(self):
        return float(np.abs(self.predicted - self.actual).mean())

    @property
    def rmse(self):
        return float(np.sqrt(((self.predicted - self.actual) ** 2).mean()))


def gaussian_process(seed=0, restarts=20):
    kernel = ConstantKernel(1.0, BOUNDS) * RBF(1.0, BOUNDS)
    model = GaussianProcessRegressor(kernel, alpha=0.01, n_restarts_optimizer=restarts, random_state=seed)
    return make_pipeline(StandardScaler(), model)


def fit(model, features, energies):
    """Fit without the warnings from optimiser restarts that stop early: the best restart is the one used."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        return model.fit(features, energies)


def leave_one_out(model, features, energies, with_std=False, jobs=-1):
    """Predict each catalyst from all the others. `with_std` needs a model that reports its uncertainty."""

    def predict(i):
        others = np.arange(len(energies)) != i
        fitted = fit(clone(model), features[others], energies[others])
        if with_std:
            mean, std = fitted.predict(features[[i]], return_std=True)
            return mean[0], std[0]
        return fitted.predict(features[[i]])[0], np.nan

    predicted, std = np.array(Parallel(jobs)(delayed(predict)(i) for i in range(len(energies)))).T
    return Validation(predicted, energies, std if with_std else None)


def suggest_model(trial):
    """One random model for `tune`. Names and ranges are the paper's, so a seed gives the same trials."""
    kind = trial.suggest_categorical("regressor", ["SVR", "RandomForest", "KRR_RBF", "KRR_Linear"])
    if kind == "SVR":
        epsilon = trial.suggest_float("epsilon", 1e-3, 1, log=True)
        model = SVR(epsilon=epsilon, C=trial.suggest_float("reg_svr", 1e-3, 10, log=True))
    elif kind == "RandomForest":
        trees = trial.suggest_int("rf_n_estimators", 10, 1000)
        depth = trial.suggest_int("rf_max_depth", 2, 32, log=True)
        model = RandomForestRegressor(n_estimators=trees, max_depth=depth, random_state=42)
    elif kind == "KRR_RBF":
        model = KernelRidge(kernel="rbf", alpha=trial.suggest_float("krr_alpha", 0.01, 1000))
    else:
        model = KernelRidge(kernel="linear", alpha=trial.suggest_float("krr_l_alpha", 0.01, 1000))
    return make_pipeline(StandardScaler(), model)


def tune(dataset, trials=100, seed=42):
    """Random search over the other regressors. Returns the Optuna study."""
    import optuna

    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=seed))
    study.optimize(lambda t: leave_one_out(suggest_model(t), dataset.features, dataset.energies).rmse, n_trials=trials)
    return study
