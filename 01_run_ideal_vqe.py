import argparse, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from tfim_vqe import config as C
from tfim_vqe.ansatz import make_ansatz
from tfim_vqe.hamiltonian import exact_solution
from tfim_vqe.vqe import ideal_sweep, save_ideal


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reps", type=int, default=C.ANSATZ_REPS, help="ansatz repetitions")
    args = ap.parse_args()

    ansatz = make_ansatz(C.N, args.reps)
    print(f"N={C.N}, ansatz reps={args.reps}, parameters={ansatz.num_parameters}")
    exact = {float(h): exact_solution(C.N, C.J, float(h)) for h in C.H_VALUES}
    ideal = ideal_sweep(ansatz, [float(h) for h in C.H_VALUES], exact=exact)
    print("saved", save_ideal(ideal))


if __name__ == "__main__":
    main()
