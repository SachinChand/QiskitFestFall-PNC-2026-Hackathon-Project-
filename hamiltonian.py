import numpy as np
from qiskit.quantum_info import SparsePauliOp, Statevector, entropy, partial_trace

from .config import J, N


def tfim_op(n: int, J: float, h: float) -> SparsePauliOp:
    zz = [("ZZ", [i, i + 1], -J) for i in range(n - 1)]
    x = [("X", [i], -h) for i in range(n)]
    return SparsePauliOp.from_sparse_list(zz + x, num_qubits=n)


def obs_ops(n: int):
    czz = SparsePauliOp.from_sparse_list([("ZZ", [i, i + 1], 1 / (n - 1)) for i in range(n - 1)], num_qubits=n)
    mx = SparsePauliOp.from_sparse_list([("X", [i], 1 / n) for i in range(n)], num_qubits=n)
    cend = SparsePauliOp.from_sparse_list([("ZZ", [0, n - 1], 1.0)], num_qubits=n)
    return [czz, mx, cend]


def energy_from_obs(obs, h: float, n: int = N, J: float = J) -> float:
    return -J * (n - 1) * obs[0] - h * n * obs[1]


def exact_solution(n: int, J: float, h: float) -> dict:
    w, v = np.linalg.eigh(tfim_op(n, J, h).to_matrix())
    psi = Statevector(np.ascontiguousarray(v[:, 0]))
    obs = np.array([psi.expectation_value(o).real for o in obs_ops(n)])
    half = entropy(partial_trace(psi, list(range(n // 2, n))), base=2)
    return dict(E=float(w[0]), gap=float(w[1] - w[0]), obs=obs, S=float(half))
