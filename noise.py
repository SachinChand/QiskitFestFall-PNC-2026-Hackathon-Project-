from qiskit.transpiler import CouplingMap
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error, thermal_relaxation_error

BASIS = ["rz", "sx", "x", "cx"]


def build_custom_noise(scale=1.0, t1=100e-6, t2=80e-6, t_1q=35e-9, t_2q=300e-9,
                       p1=2e-4, p2=3e-3, p01=0.01, p10=0.025) -> NoiseModel:
    p1, p2, p01, p10 = p1 * scale, p2 * scale, p01 * scale, p10 * scale
    t1, t2 = t1 / scale, t2 / scale
    nm = NoiseModel(basis_gates=BASIS)
    e1 = depolarizing_error(p1, 1).compose(thermal_relaxation_error(t1, t2, t_1q))
    tr2 = thermal_relaxation_error(t1, t2, t_2q)
    e2 = depolarizing_error(p2, 2).compose(tr2.tensor(tr2))
    nm.add_all_qubit_quantum_error(e1, ["sx", "x"])
    nm.add_all_qubit_quantum_error(e2, ["cx"])
    nm.add_all_qubit_readout_error(ReadoutError([[1 - p01, p01], [p10, 1 - p10]]))
    return nm


def make_simulator(n, source="custom", scale=1.0, seed=1234):
    if source == "custom":
        nm = build_custom_noise(scale)
        sim = AerSimulator(noise_model=nm, seed_simulator=seed)
        pm = generate_preset_pass_manager(optimization_level=1, basis_gates=BASIS,
                                          coupling_map=CouplingMap.from_line(n), seed_transpiler=seed)
        return sim, pm
    if source == "fake_backend":
        from qiskit_ibm_runtime.fake_provider import FakeSherbrooke
        fake = FakeSherbrooke()
        sim = AerSimulator.from_backend(fake, seed_simulator=seed)
        pm = generate_preset_pass_manager(optimization_level=1, backend=fake,
                                          initial_layout=list(range(n)), seed_transpiler=seed)
        return sim, pm
    raise ValueError(f"unknown noise source {source!r}")
