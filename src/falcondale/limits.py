"""Conservative resource limits for statevector simulation models."""

MAX_QSVC_QUBITS = 16
# QSM pads its input Hamiltonian to 2**ceil(log2(n+1)) and diagonalizes it per sample.
# Bound the cubic eigendecomposition work for ordinary tabular inputs.
MAX_QSM_FEATURES = 32
