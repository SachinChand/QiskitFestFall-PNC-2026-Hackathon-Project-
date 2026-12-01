import numpy as np
from qiskit import QuantumCircuit

from . import config as C
from .hamiltonian import energy_from_obs


def counts_to_probs(counts, n):
    p = np.zeros(2 ** n)
    for key, v in counts.items():
        p[int(key.replace(" ", ""), 2)] += v
    return p / p.sum()


def z_expect(p, qubits):
    idx = np.arange(len(p))
    parity = sum((idx >> q) & 1 for q in qubits) % 2
    return float(np.sum(p * (1 - 2 * parity)))


def prob_bit(p, q, bit):
    idx = np.arange(len(p))
    return float(np.sum(p[((idx >> q) & 1) == bit]))


def observables_from_probs(pz, px, n):
    czz = np.mean([z_expect(pz, [i, i + 1]) for i in range(n - 1)])
    mx = np.mean([z_expect(px, [i]) for i in range(n)])
    cend = z_expect(pz, [0, n - 1])
    return np.array([czz, mx, cend])


def extrapolate(lams, ys, method):
    lams, ys = np.asarray(lams, float), np.asarray(ys, float)
    if method == "linear":
        return float(np.polyval(np.polyfit(lams, ys, 1), 0.0))
    if method == "richardson":
        return float(np.polyval(np.polyfit(lams, ys, len(lams) - 1), 0.0))
    if method == "exp":
        if np.all(np.sign(ys) == np.sign(ys[0])) and np.all(ys != 0):
            _, icpt = np.polyfit(lams, np.log(np.abs(ys)), 1)
            return float(np.sign(ys[0]) * np.exp(icpt))
        return float(np.polyval(np.polyfit(lams, ys, 1), 0.0))
    raise ValueError(method)


class NoisyEngine:
    VARIANTS = ["raw", "rem", "zne", "rem+zne"]

    def __init__(self, ansatz, backend, pass_manager, n, shots, seed, zne_factors=C.ZNE_FACTORS,
                 zne_method=C.ZNE_METHOD):
        self.ansatz, self.backend, self.pm = ansatz, backend, pass_manager
        self.n, self.shots, self.seed = n, shots, seed
        self.zne_factors, self.zne_method = tuple(zne_factors), zne_method
        self.A = None
        self._counter = 0

    def circuit(self, params, k, basis):
        base = self.ansatz.assign_parameters(params)
        qc = QuantumCircuit(self.n)
        qc.compose(base, inplace=True)
        for _ in range(k):
            qc.barrier(); qc.compose(base.inverse(), inplace=True)
            qc.barrier(); qc.compose(base, inplace=True)
        qc.barrier()
        if basis == "x":
            qc.h(range(self.n))
        qc.measure_all()
        return self.pm.run(qc)

    def _run(self, circuits):
        self._counter += 1
        job = self.backend.run(circuits, shots=self.shots, seed_simulator=self.seed + self._counter)
        return [counts_to_probs(c, self.n) for c in job.result().get_counts()]

    def calibrate_readout(self, shots=40000):
        old, self.shots = self.shots, shots
        c0 = QuantumCircuit(self.n); c0.measure_all()
        c1 = QuantumCircuit(self.n); c1.x(range(self.n)); c1.measure_all()
        p0, p1 = self._run([self.pm.run(c0), self.pm.run(c1)])
        self.shots = old
        mats = []
        for q in range(self.n):
            e0 = 1 - prob_bit(p0, q, 0)
            e1 = 1 - prob_bit(p1, q, 1)
            mats.append(np.array([[1 - e0, e1], [e0, 1 - e1]]))
        A = mats[-1]
        for m in reversed(mats[:-1]):
            A = np.kron(A, m)
        self.A, self.A_inv = A, np.linalg.inv(A)
        self.readout_params = [(m[1, 0], m[0, 1]) for m in mats]
        return self.readout_params

    def evaluate(self, params, h, repeats):
        if self.A is None:
            self.calibrate_readout()
        ks = [(f - 1) // 2 for f in self.zne_factors]
        out = {v: [] for v in self.VARIANTS}
        per_lambda = []

        def pack(o):
            return np.concatenate([[energy_from_obs(o, h, self.n)], o])

        for _ in range(repeats):
            probs = self._run([self.circuit(params, k, b) for k in ks for b in ("z", "x")])
            O_raw, O_rem = [], []
            for i in range(len(ks)):
                pz, px = probs[2 * i], probs[2 * i + 1]
                O_raw.append(observables_from_probs(pz, px, self.n))
                O_rem.append(observables_from_probs(self.A_inv @ pz, self.A_inv @ px, self.n))
            O_raw, O_rem = np.array(O_raw), np.array(O_rem)
            per_lambda.append((O_raw, O_rem))
            zne = lambda O: np.array([extrapolate(self.zne_factors, O[:, j], self.zne_method) for j in range(3)])
            out["raw"].append(pack(O_raw[0]))
            out["rem"].append(pack(O_rem[0]))
            out["zne"].append(pack(zne(O_raw)))
            out["rem+zne"].append(pack(zne(O_rem)))
        return {k: np.array(v) for k, v in out.items()}, per_lambda
