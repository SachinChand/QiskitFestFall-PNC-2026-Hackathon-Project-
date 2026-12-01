try:
    from qiskit.circuit.library import real_amplitudes

    def make_ansatz(n: int, reps: int):
        return real_amplitudes(n, reps=reps, entanglement="linear")
except ImportError:
    from qiskit.circuit.library import RealAmplitudes

    def make_ansatz(n: int, reps: int):
        return RealAmplitudes(n, reps=reps, entanglement="linear")
