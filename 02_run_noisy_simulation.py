import argparse, pathlib, sys, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from tfim_vqe import config as C
from tfim_vqe.analysis import build_dataframe, save_per_lambda
from tfim_vqe.ansatz import make_ansatz
from tfim_vqe.hamiltonian import exact_solution
from tfim_vqe.mitigation import NoisyEngine
from tfim_vqe.noise import make_simulator
from tfim_vqe.vqe import load_ideal


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--shots", type=int, default=None)
    ap.add_argument("--repeats", type=int, default=None)
    ap.add_argument("--reps", type=int, default=C.ANSATZ_REPS)
    ap.add_argument("--noise-source", default=C.NOISE_SOURCE, choices=["custom", "fake_backend"])
    ap.add_argument("--noise-scale", type=float, default=C.NOISE_SCALE)
    ap.add_argument("--zne-method", default=C.ZNE_METHOD, choices=["linear", "richardson", "exp"])
    ap.add_argument("--noise-scan", action="store_true")
    args = ap.parse_args()

    shots = args.shots or (2048 if args.quick else C.SHOTS)
    repeats = args.repeats or (2 if args.quick else C.REPEATS)
    ansatz = make_ansatz(C.N, args.reps)
    ideal = load_ideal()
    exact = {float(h): exact_solution(C.N, C.J, float(h)) for h in C.H_VALUES}

    sim, pm = make_simulator(C.N, args.noise_source, args.noise_scale, C.SEED)
    engine = NoisyEngine(ansatz, sim, pm, C.N, shots, C.SEED, zne_method=args.zne_method)
    print("readout calibration (P(1|0), P(0|1)):", [(round(float(a), 4), round(float(b), 4)) for a, b in engine.calibrate_readout()])

    t0 = time.time()
    SIM = {}
    for h in map(float, C.H_VALUES):
        res, per_lam = engine.evaluate(ideal[h]["params"], h, repeats)
        SIM[h] = dict(res=res, per_lam=per_lam)
        print(f"h={h:4.2f} exact={exact[h]['E']:+.4f} | raw={res['raw'][:, 0].mean():+.4f} rem={res['rem'][:, 0].mean():+.4f}"
              f" rem+zne={res['rem+zne'][:, 0].mean():+.4f} +- {res['rem+zne'][:, 0].std():.4f}")
    print(f"sweep done in {time.time() - t0:.0f}s")

    df = build_dataframe(SIM, ideal, exact)
    df.to_csv(C.RESULTS_DIR / "sweep_simulation.csv", index=False)
    save_per_lambda(SIM)
    (C.RESULTS_DIR / "run_info.txt").write_text(
        f"shots={shots}\nrepeats={repeats}\nnoise_source={args.noise_source}\nnoise_scale={args.noise_scale}\n"
        f"zne_method={args.zne_method}\nseed={C.SEED}\nansatz_reps={args.reps}\n")

    if args.noise_scan and args.noise_source == "custom":
        hc = float(C.H_VALUES[np.argmin(np.abs(np.asarray(C.H_VALUES) - 1.0))])
        rows = []
        for sc in [0.25, 0.5, 1.0, 2.0, 4.0]:
            s2, pm2 = make_simulator(C.N, "custom", sc, C.SEED)
            eng = NoisyEngine(ansatz, s2, pm2, C.N, shots, C.SEED + 7, zne_method=args.zne_method)
            res, _ = eng.evaluate(ideal[hc]["params"], hc, max(10, repeats))
            for v in ["raw", "rem", "rem+zne"]:
                rows.append(dict(noise_scale=sc, setting=v, E_err=abs(res[v][:, 0].mean() - exact[hc]["E"]),
                                 E_std=res[v][:, 0].std()))
        pd.DataFrame(rows).to_csv(C.RESULTS_DIR / "noise_scan.csv", index=False)
        print("noise scan saved")
    print("Next: python scripts/04_make_plots.py")


if __name__ == "__main__":
    main()
