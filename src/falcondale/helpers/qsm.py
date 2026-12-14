"""Quantum Spectral Model classifier using input-conditioned Hamiltonian encodings."""

from __future__ import annotations

import math

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

from .._optional import optional_dependencies
from ..limits import MAX_QSM_FEATURES

with optional_dependencies("qml"):
    import pennylane as qml
    import torch


def hankel_block_unitary(X: np.ndarray, time: float = 0.1) -> np.ndarray:
    """Encode each row as ``exp(-i H(x) time / 2)`` for a Hankel block Hamiltonian.

    The row is lifted to a Hankel matrix, then embedded in the symmetric block
    matrix ``[[0, H], [H.T, 0]]``. Its data-dependent eigengaps form the spectral
    encoding. The returned array has shape ``(samples, dimension, dimension)``.
    """
    values = np.asarray(X, dtype=np.float64)
    single = values.ndim == 1
    if single:
        values = values[None, :]
    if values.ndim != 2 or values.shape[1] < 2:
        raise ValueError("QSM needs a 2D feature array with at least two columns")
    if not np.isfinite(values).all():
        raise ValueError("QSM features must be finite")

    n_samples, n_features = values.shape
    window = n_features // 2
    columns = n_features - window + 1
    trajectory = np.stack([values[:, offset : offset + columns] for offset in range(window)], axis=1)
    size = window + columns
    dimension = 1 << (size - 1).bit_length()
    hamiltonians = np.zeros((n_samples, dimension, dimension), dtype=np.float64)
    hamiltonians[:, :window, window:size] = trajectory
    hamiltonians[:, window:size, :window] = trajectory.swapaxes(1, 2)
    if dimension > size:
        indexes = np.arange(size, dimension)
        hamiltonians[:, indexes, indexes] = 1.0

    eigenvalues, eigenvectors = np.linalg.eigh(hamiltonians)
    phases = np.exp(-0.5j * time * eigenvalues)
    unitaries = (eigenvectors * phases[:, None, :]) @ eigenvectors.swapaxes(1, 2)
    return unitaries[0] if single else unitaries


class QSMClassifier(ClassifierMixin, BaseEstimator):
    """PennyLane classifier with Quantum Spectral Model data encoding.

    Each sample is uploaded through a Hankel-derived Hamiltonian whose eigengaps
    depend on that sample. The upload is precomputed once; trainable two-qubit
    special-unitary layers mix neighbouring qubits between repeated uploads.
    """

    def __init__(
        self,
        uploads: int = 3,
        epochs: int = 20,
        batch_size: int = 32,
        learning_rate: float = 0.01,
        time: float = 0.1,
        random_state: int | None = None,
        verbose: bool = False,
    ):
        self.uploads = uploads
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.time = time
        self.random_state = random_state
        self.verbose = verbose

    def _build_circuit(self) -> None:
        n_qubits = self.n_qubits_
        device = qml.device("default.qubit", wires=n_qubits)
        pairs = list(range(0, n_qubits - 1, 2)) + list(range(1, n_qubits - 1, 2))

        @qml.qnode(device, interface="torch", diff_method="backprop")
        def circuit(unitaries, weights):
            for layer in range(self.uploads):
                qml.QubitUnitary(unitaries, wires=range(n_qubits))
                for pair, parameters in zip(pairs, weights[layer], strict=True):
                    qml.SpecialUnitary(parameters, wires=[pair, pair + 1])
            return [qml.expval(qml.PauliZ(wire)) for wire in range(n_qubits)]

        self._circuit = circuit

    def _logits(self, unitaries):
        if getattr(self, "_circuit", None) is None:
            self._build_circuit()
        observables = self._circuit(unitaries, self.weights_)
        return self.readout_(torch.stack(observables, dim=-1))

    def fit(self, X, y):
        features = np.asarray(X, dtype=np.float64)
        if features.ndim != 2 or features.shape[1] < 2:
            raise ValueError("QSM needs a 2D feature array with at least two columns")
        if features.shape[1] > MAX_QSM_FEATURES:
            raise ValueError(f"QSM supports at most {MAX_QSM_FEATURES} features")
        if not np.isfinite(features).all():
            raise ValueError("QSM features must be finite")
        if self.uploads < 1 or self.epochs < 1 or self.batch_size < 1:
            raise ValueError("uploads, epochs and batch_size must be positive")

        self.classes_, labels = np.unique(np.asarray(y), return_inverse=True)
        if len(self.classes_) < 2:
            raise ValueError("QSM requires at least two target classes")
        self.n_features_in_ = features.shape[1]
        self.n_qubits_ = max(1, math.ceil(math.log2(features.shape[1] + 1)))
        unitaries = hankel_block_unitary(features, time=self.time)
        self._build_circuit()

        generator = torch.Generator().manual_seed(self.random_state) if self.random_state is not None else None
        self.weights_ = torch.nn.Parameter(
            0.1
            * torch.randn(
                self.uploads,
                max(0, self.n_qubits_ - 1),
                15,
                generator=generator,
                dtype=torch.float64,
            )
        )
        self.readout_ = torch.nn.Linear(self.n_qubits_, len(self.classes_), dtype=torch.float64)
        optimizer = torch.optim.Adam([self.weights_, *self.readout_.parameters()], lr=self.learning_rate)
        unitary_tensor = torch.tensor(unitaries, dtype=torch.complex128)
        label_tensor = torch.tensor(labels, dtype=torch.long)

        self.history_ = []
        for epoch in range(self.epochs):
            order = torch.randperm(len(features), generator=generator)
            for indexes in order.split(self.batch_size):
                optimizer.zero_grad()
                loss = torch.nn.functional.cross_entropy(self._logits(unitary_tensor[indexes]), label_tensor[indexes])
                loss.backward()
                optimizer.step()
            with torch.no_grad():
                logits = self._logits(unitary_tensor)
                loss_value = torch.nn.functional.cross_entropy(logits, label_tensor).item()
                accuracy = (logits.argmax(dim=-1) == label_tensor).double().mean().item()
            self.history_.append((loss_value, accuracy))
            if self.verbose:
                print(f"Epoch: {epoch + 1:4d} | loss: {loss_value:.6f} | accuracy: {accuracy:.4f}")
        return self

    def predict_proba(self, X):
        features = np.asarray(X, dtype=np.float64)
        if features.ndim != 2 or features.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} features per sample")
        unitaries = torch.tensor(hankel_block_unitary(features, time=self.time), dtype=torch.complex128)
        with torch.no_grad():
            return torch.softmax(self._logits(unitaries), dim=-1).cpu().numpy()

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_circuit"] = None
        return state
