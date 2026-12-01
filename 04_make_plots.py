import argparse, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from tfim_vqe import config as C
from tfim_vqe.analysis import (load_hardware, load_per_lambda, plot_main, plot_noise_scan, plot_zne,
                               summary_table, zne_ablation)
from tfim_vqe.hamiltonian import exact_solution


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--show", action="store_true", help="open the main figure window")
    args = ap.parse_args()
    R = C.RESULTS_DIR
    df = pd.read_csv(R / "sweep_simulation.csv")
    info = dict(l.split("=") for l in (R / "run_info.txt").read_text().split()) if (R / "run_info.txt").exists() else {}
    exact = {float(h): exact_solution(C.N, C.J, float(h)) for h in df.h.unique()}
    hw = load_hardware()

    plot_main(df, hw, R / "fig_main.png", shots=int(info.get("shots", C.SHOTS)), repeats=int(info.get("repeats", C.REPEATS)),
              show=args.show)
    summ = summary_table(df); summ.to_csv(R / "summary_table.csv", index=False)
    print("\n== Summary ==\n", summ.to_string(index=False))

    per_lam = load_per_lambda()
    hc = min(per_lam, key=lambda h: abs(h - 1.0))
    plot_zne(per_lam, exact, hc, R / "fig_zne.png")
    print("\n== ZNE extrapolator ablation ==\n", zne_ablation(per_lam, exact).to_string(index=False))

    if (R / "noise_scan.csv").exists():
        plot_noise_scan(pd.read_csv(R / "noise_scan.csv"), R / "fig_noise_scan.png", hc)

    if hw:
        rows = [dict(h=h, mode=k, E=v["vals"][0], E_exact=exact[h]["E"] if h in exact else np.nan,
                     X=v["vals"][2], C_end=v["vals"][3]) for h, d in sorted(hw.items()) for k, v in d.items()]
        tab = pd.DataFrame(rows).round(4); tab.to_csv(R / "hardware_table.csv", index=False)
        print("\n== Hardware ==\n", tab.to_string(index=False))
    print("\nfigures written to", R)


if __name__ == "__main__":
    main()
