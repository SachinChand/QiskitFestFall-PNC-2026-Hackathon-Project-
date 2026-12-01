import json
import os

import numpy as np
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

from . import config as C
from .hamiltonian import energy_from_obs, obs_ops


def get_service():
    from qiskit_ibm_runtime import QiskitRuntimeService
    token, instance = os.environ.get("IBM_QUANTUM_TOKEN"), os.environ.get("IBM_QUANTUM_INSTANCE")
    if token:
        return QiskitRuntimeService(channel="ibm_quantum_platform", token=token, instance=instance)
    return QiskitRuntimeService()


def select_backend(service, name=None, n=C.N):
    if name:
        return service.backend(name)
    return service.least_busy(operational=True, simulator=False, min_num_qubits=n)


def dry_run_backend():
    from qiskit_aer import AerSimulator
    from qiskit_ibm_runtime.fake_provider import FakeNairobiV2
    fake = FakeNairobiV2()
    return fake, AerSimulator.from_backend(fake)


def submit(ansatz, ideal, backend, mode, dry_run=False, h_values=C.HW_H, shots=C.HW_SHOTS,
           zne_factors=C.ZNE_FACTORS, seed=C.SEED, n=C.N):
    from qiskit_ibm_runtime import EstimatorV2 as Estimator
    pm = generate_preset_pass_manager(optimization_level=3, backend=backend, seed_transpiler=seed)
    isa = pm.run(ansatz)
    obs = [o.apply_layout(isa.layout) for o in obs_ops(n)]
    print(f"backend {backend.name}: ISA depth {isa.depth()}, two-qubit gates {isa.num_nonlocal_gates()}, "
          f"layout qubits {isa.layout.final_index_layout() if isa.layout else 'n/a'}")
    pubs = [(isa, obs, np.array(ideal[float(h)]["params"])) for h in h_values]

    jobs = {}
    for key, level in (("raw", 0), ("mitigated", 2)):
        est = Estimator(mode=mode)
        est.options.default_shots = shots
        if not dry_run:
            est.options.resilience_level = level
            if level > 0:
                est.options.resilience.zne.noise_factors = list(zne_factors)
                est.options.resilience.zne.extrapolator = "exponential"
                est.options.twirling.enable_gates = True
                est.options.twirling.enable_measure = True
                est.options.dynamical_decoupling.enable = True
                est.options.dynamical_decoupling.sequence_type = "XpXm"
        jobs[key] = est.run(pubs)
        jid = jobs[key].job_id() if hasattr(jobs[key], "job_id") else "local"
        print(f"submitted {key}: job id {jid}")
    return jobs


def save_job_ids(jobs, backend_name, h_values=C.HW_H, path=None):
    path = path or C.RESULTS_DIR / "hardware_jobs.json"
    json.dump({"backend": backend_name, "h_values": [float(h) for h in h_values],
               "jobs": {k: j.job_id() for k, j in jobs.items()}}, open(path, "w"), indent=1)
    return path


def collect(jobs_or_ids, h_values=C.HW_H, n=C.N, J=C.J, backend_name="", out_path=None, service=None):
    out = {}
    for key, job in jobs_or_ids.items():
        if isinstance(job, str):
            job = service.job(job)
        print(f"waiting for {key} job ...")
        result = job.result()
        for h, pr in zip(h_values, result):
            czz, mx, cend = [float(v) for v in np.atleast_1d(pr.data.evs)]
            stds = [float(v) for v in np.atleast_1d(pr.data.stds)]
            e_std = float(np.hypot((n - 1) * J * stds[0], h * n * stds[1]))
            out.setdefault(str(h), {})[key] = dict(vals=[float(energy_from_obs([czz, mx], h, n, J)), czz, mx, cend],
                                                    stds=[e_std] + stds)
    out["_backend"] = backend_name
    out_path = out_path or C.RESULTS_DIR / "hardware_results.json"
    json.dump(out, open(out_path, "w"), indent=1)
    return out, out_path
