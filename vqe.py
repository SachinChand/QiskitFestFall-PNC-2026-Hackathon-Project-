import json
import time

import numpy as np
from qiskit.quantum_info import Statevector
from scipy.optimize import minimize

from . import config as C
from .hamiltonian import tfim_op


def ideal_energy(ansatz, params, Hmat) -> float:
    psi = Statevector(ansatz.assign_parameters(params)).data
    return float(np.real(np.vdot(psi, Hmat @ psi)))


def run_vqe(ansatz, h, starts, n=C.N, J=C.J, maxiter=300):
    Hmat = tfim_op(n, J, h).to_matrix()
    best = None
    for x0 in starts:
        r = minimize(lambda p: ideal_energy(ansatz, p, Hmat), x0, method="BFGS",
                     options=dict(maxiter=maxiter, gtol=1e-7))
        if best is None or r.fun < best.fun:
            best = r
    return best


def ideal_sweep(ansatz, h_values=C.H_VALUES, seed=C.SEED, exact=None, verbose=True) -> dict:
    rng = np.random.default_rng(seed)
    out, prev = {}, None
    t0 = time.time()
    for h in h_values:
        n_rand = 6 if prev is None else 5
        starts = [rng.uniform(-np.pi, np.pi, ansatz.num_parameters) for _ in range(n_rand)]
        if prev is not None:
            starts.insert(0, prev)
        r = run_vqe(ansatz, h, starts)
        prev = r.x
        out[float(h)] = dict(params=r.x.tolist(), E=float(r.fun))
        if verbose:
            msg = f"h={h:4.2f}  E_vqe={r.fun:+.6f}"
            if exact is not None:
                msg += f"  E_exact={exact[h]['E']:+.6f}  err={r.fun - exact[h]['E']:.2e}"
            print(msg)
    if verbose:
        print(f"ideal VQE sweep finished in {time.time() - t0:.0f}s")
    return out


def save_ideal(ideal: dict, path=None):
    path = path or C.RESULTS_DIR / "ideal_vqe.json"
    json.dump({str(h): v for h, v in ideal.items()}, open(path, "w"), indent=1)
    return path


def load_ideal(path=None) -> dict:
    path = path or C.RESULTS_DIR / "ideal_vqe.json"
    return {float(k): v for k, v in json.load(open(path)).items()}
