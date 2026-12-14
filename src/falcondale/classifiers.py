"""
Module implementing the classification methods.

Every model is a scikit-learn compatible estimator, so they can also be used outside
Falcondale (pipelines, cross validation, grid search,...):

* **svc**: Classical Support Vector Classifier, a useful baseline
* **qsvc**: Quantum Support Vector Classifier (Qiskit or PennyLane backends)
* **qnn**: Quantum Neural Network

Quantum models require the optional `qml` dependencies: `pip install "falcondale[qml]"`.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Protocol, Self

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

from ._optional import optional_dependencies
from .data import Dataset
from .exceptions import TooManyQubitsNeeded
from .limits import MAX_QSM_FEATURES, MAX_QSVC_QUBITS

if TYPE_CHECKING:
    from .helpers.qnn import QNNClassifier


def _with_probabilities(svc: SVC) -> CalibratedClassifierCV:
    """SVCs only provide decision values, probabilities are obtained by Platt scaling."""
    return CalibratedClassifierCV(svc, ensemble=False)


def build_svc(num_features: int, **kwargs: Any) -> CalibratedClassifierCV:
    """Classical SVC with an RBF kernel."""
    return _with_probabilities(SVC(**kwargs))


def _fit_svc_for_data(X: np.ndarray, y: np.ndarray):
    """Calibrate with as many folds as the smallest class can support."""
    counts = np.unique(y, return_counts=True)[1]
    folds = min(5, int(min(counts)))
    if folds < 2:
        return SVC(probability=True).fit(X, y)
    return CalibratedClassifierCV(SVC(), cv=folds, ensemble=False).fit(X, y)


def build_qsvc(
    num_features: int, backend: str = "qiskit", verbose: bool = False, **kwargs: Any
) -> CalibratedClassifierCV:
    """
    Quantum Support Vector Classifier, one qubit per feature.

    Kernels are computed from statevectors simulated once per sample, which is much lighter
    than running a circuit for every pair of samples.

    Args:
        num_features (int): Number of features (qubits) to encode
        backend (str): "qiskit" (ZZ feature map) or "pennylane" (angle embedding)
        verbose (bool): Verbose SVC training
        **kwargs: Additional SVC arguments (C, class_weight,...)
    """
    if num_features > MAX_QSVC_QUBITS:
        raise TooManyQubitsNeeded(num_features, MAX_QSVC_QUBITS)

    backend = backend.lower()
    if backend == "qiskit":
        with optional_dependencies("qml"):
            from qiskit.circuit.library import zz_feature_map
            from qiskit_machine_learning.algorithms import QSVC
            from qiskit_machine_learning.kernels import FidelityStatevectorKernel

        kernel = FidelityStatevectorKernel(feature_map=zz_feature_map(feature_dimension=num_features, reps=2))
        kwargs.setdefault("C", 100)
        return _with_probabilities(QSVC(quantum_kernel=kernel, verbose=verbose, **kwargs))
    if backend == "pennylane":
        from .helpers.kernels import AngleKernel

        kwargs.setdefault("class_weight", "balanced")
        return _with_probabilities(SVC(kernel=AngleKernel(), verbose=verbose, **kwargs))

    raise ValueError(f"Unknown QSVC backend '{backend}'. Available ones: ['pennylane', 'qiskit']")


def build_qnn(num_features: int, **kwargs: Any) -> QNNClassifier:
    """Quantum Neural Network, see `QNNClassifier` for the available arguments."""
    from .helpers.qnn import QNNClassifier

    return QNNClassifier(**kwargs)


def build_qsm(num_features: int, **kwargs: Any):
    """Quantum Spectral Model classifier with input-conditioned Hamiltonian encoding."""
    if not 2 <= num_features <= MAX_QSM_FEATURES:
        raise ValueError(f"QSM supports between 2 and {MAX_QSM_FEATURES} features")
    from .helpers.qsm import QSMClassifier

    return QSMClassifier(**kwargs)


class QuantumEnsembleClassifier(ClassifierMixin, BaseEstimator):
    """Route samples to a QSM specialist when a learned router predicts a gain.

    A cross-fitted router is trained on per-sample log-loss improvements of QSM
    over a calibrated SVC. Final experts are then fitted on all available data.
    This keeps router targets out-of-fold and prevents training-label leakage.
    """

    def __init__(self, folds: int = 3, min_gain: float = 0.0, qsm_options: dict | None = None):
        self.folds = folds
        self.min_gain = min_gain
        self.qsm_options = qsm_options

    def fit(self, X, y):
        features = np.asarray(X, dtype=float)
        labels = np.asarray(y)
        if self.folds < 2:
            raise ValueError("folds must be at least 2")
        self.classes_ = np.unique(labels)
        class_counts = np.unique(labels, return_counts=True)[1]
        n_splits = min(self.folds, int(min(class_counts)) // 2)
        self.n_features_in_ = features.shape[1]
        if n_splits < 2:
            self.classical_ = _fit_svc_for_data(features, labels)
            self.quantum_ = None
            self.router_ = None
            return self

        oof_gain = np.zeros(len(labels), dtype=float)
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
        qsm_options = dict(self.qsm_options or {})
        base_seed = qsm_options.pop("random_state", 0)
        base_seed = 0 if base_seed is None else base_seed
        for fold, (train, valid) in enumerate(splitter.split(features, labels)):
            classical = _fit_svc_for_data(features[train], labels[train])
            quantum = build_qsm(features.shape[1], random_state=base_seed + fold, **qsm_options).fit(
                features[train], labels[train]
            )
            p_classical = _aligned_proba(classical, features[valid], self.classes_)
            p_quantum = _aligned_proba(quantum, features[valid], self.classes_)
            y_index = np.searchsorted(self.classes_, labels[valid])
            row_index = np.arange(len(valid))
            classical_loss = -np.log(np.clip(p_classical[row_index, y_index], 1e-12, 1.0))
            quantum_loss = -np.log(np.clip(p_quantum[row_index, y_index], 1e-12, 1.0))
            oof_gain[valid] = classical_loss - quantum_loss

        if float(np.max(oof_gain)) <= self.min_gain:
            self.classical_ = _fit_svc_for_data(features, labels)
            self.quantum_ = None
            self.router_ = None
            return self

        leaf_size = max(2, min(20, len(labels) // 10))
        self.router_ = HistGradientBoostingRegressor(
            max_iter=100, l2_regularization=1.0, min_samples_leaf=leaf_size, random_state=0
        ).fit(features, oof_gain)
        self.classical_ = _fit_svc_for_data(features, labels)
        self.quantum_ = build_qsm(features.shape[1], random_state=base_seed + n_splits, **qsm_options).fit(
            features, labels
        )
        return self

    def _route(self, X):
        if self.router_ is None or self.quantum_ is None:
            return np.zeros(len(X), dtype=bool)
        return self.router_.predict(X) > self.min_gain

    def predict_proba(self, X):
        features = np.asarray(X, dtype=float)
        classical = _aligned_proba(self.classical_, features, self.classes_)
        route = self._route(features)
        if route.any():
            quantum = _aligned_proba(self.quantum_, features[route], self.classes_)
            classical[route] = quantum
        return classical

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def _aligned_proba(estimator, X, classes: np.ndarray) -> np.ndarray:
    """Return estimator probabilities in the requested class order."""
    probabilities = estimator.predict_proba(X)
    aligned = np.zeros((len(X), len(classes)), dtype=float)
    for index, label in enumerate(estimator.classes_):
        aligned[:, np.searchsorted(classes, label)] = probabilities[:, index]
    return aligned


def build_ensemble(num_features: int, folds: int = 3, min_gain: float = 0.0, **qsm_options: Any):
    """Classical/QSM ensemble with cross-fitted sample-level gain routing."""
    return QuantumEnsembleClassifier(folds=folds, min_gain=min_gain, qsm_options=qsm_options)


class Classifier(Protocol):
    """Scikit-learn like classifier"""

    def fit(self, X, y) -> Self: ...
    def predict(self, X) -> np.ndarray: ...
    def predict_proba(self, X) -> np.ndarray: ...


MODELS: dict[str, Callable[..., Classifier]] = {
    "svc": build_svc,
    "qsvc": build_qsvc,
    "qnn": build_qnn,
    "qsm": build_qsm,
    "ensemble": build_ensemble,
}


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray) -> dict[str, float]:
    """
    Classification metrics. Binary problems use the second class as the positive one,
    multiclass problems use macro averages.

    Args:
        y_true (np.ndarray): Actual labels
        y_pred (np.ndarray): Predicted labels
        y_proba (np.ndarray): Predicted probabilities (samples x classes)

    Returns:
        dict[str, float]: Metric name and value
    """
    labels = np.unique(y_true)
    binary = len(labels) == 2
    average = "binary" if binary else "macro"
    pos_label = labels[-1] if binary else 1

    metrics = {
        "recall": recall_score(y_true, y_pred, average=average, pos_label=pos_label, zero_division=0),
        "precision": precision_score(y_true, y_pred, average=average, pos_label=pos_label, zero_division=0),
        "f1": f1_score(y_true, y_pred, average=average, pos_label=pos_label, zero_division=0),
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced accuracy": balanced_accuracy_score(y_true, y_pred),
        "auc": roc_auc_score(y_true, y_proba[:, -1]) if binary else roc_auc_score(y_true, y_proba, multi_class="ovr"),
    }
    if binary:
        metrics["specificity"] = recall_score(y_true, y_pred, pos_label=labels[0], zero_division=0)

    return {name: float(value) for name, value in metrics.items()}


def train_and_evaluate(
    model: str, dataset: Dataset, test_size: float = 0.3, **kwargs: Any
) -> tuple[Classifier, str, dict[str, float]]:
    """
    Builds the requested model, trains it on a train split and evaluates it on the test split.

    Args:
        model (str): One of the keys in `MODELS`
        dataset (Dataset): Preprocessed dataset
        test_size (float): Ratio of samples kept for testing
        **kwargs: Model specific arguments

    Returns:
        tuple: fitted estimator, classification report and metrics dictionary
    """
    if model not in MODELS:
        raise ValueError(f"Unknown model '{model}'. Available ones: {sorted(MODELS)}")

    x_train, x_test, y_train, y_test = dataset.train_test_split(test_size=test_size)
    estimator = MODELS[model](x_train.shape[1], **kwargs)

    estimator.fit(x_train.to_numpy(), y_train)

    y_pred = estimator.predict(x_test.to_numpy())
    y_proba = estimator.predict_proba(x_test.to_numpy())

    return estimator, classification_report(y_test, y_pred), compute_metrics(y_test, y_pred, y_proba)
