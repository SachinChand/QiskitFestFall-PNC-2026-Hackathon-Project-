import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from tfim_vqe import config as C
from tfim_vqe.ansatz import make_ansatz
from tfim_vqe.hamiltonian import energy_from_obs, exact_solution, obs_ops
from tfim_vqe.mitigation import NoisyEngine, extrapolate, observables_from_probs
from tfim_vqe.noise import make_simulator
from tfim_vqe.vqe import run_vqe


def test_energy_decomposition_matches_hamiltonian():
    from qiskit.quantum_info import Statevector
    rng = np.random.default_rng(0)
    psi = Statevector(rng.normal(size=16) + 1j * rng.normal(size=16)); psi = Statevector(psi.data / np.linalg.norm(psi.data))
    obs = [psi.expectation_value(o).real for o in obs_ops(4)]
    from tfim_vqe.hamiltonian import tfim_op
    assert abs(energy_from_obs(obs, 0.7) - psi.expectation_value(tfim_op(4, 1.0, 0.7)).real) < 1e-10


def test_exact_limits():
    assert abs(exact_solution(4, 1.0, 1e-3)["E"] + 3.0) < 1e-2
    assert abs(exact_solution(4, 1.0, 50.0)["E"] + 200.0) < 0.1


def test_vqe_reaches_exact():
    ansatz = make_ansatz(4, 2)
    rng = np.random.default_rng(1)
    r = run_vqe(ansatz, 1.0, [rng.uniform(-np.pi, np.pi, 12) for _ in range(3)])
    assert r.fun - exact_solution(4, 1.0, 1.0)["E"] < 5e-3


def test_zne_extrapolators():
    lam = np.array([1, 3, 5.]); y = 0.8 * np.exp(-0.1 * lam)
    assert abs(extrapolate(lam, y, "exp") - 0.8) < 1e-9
    assert abs(extrapolate(lam, 1 - 0.1 * lam, "linear") - 1.0) < 1e-9


def test_folding_scales_gate_count_and_readout_calibration():
    ansatz = make_ansatz(4, 2)
    sim, pm = make_simulator(4, "custom")
    eng = NoisyEngine(ansatz, sim, pm, 4, 4000, 1)
    p = np.zeros(12)
    cx = [eng.circuit(p, k, "z").count_ops().get("cx", 0) for k in (0, 1, 2)]
    assert cx == [6, 18, 30]
    (e0, e1), *_ = eng.calibrate_readout(shots=60000)
    assert abs(e0 - 0.01) < 0.004 and abs(e1 - 0.025) < 0.006
