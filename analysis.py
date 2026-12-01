import json

import matplotlib
import numpy as np
import pandas as pd

from . import config as C
from .hamiltonian import energy_from_obs
from .mitigation import extrapolate

STY = {"exact": dict(c="k", ls="-", m=None, label="Exact diagonalization"),
       "ideal VQE": dict(c="tab:green", ls="--", m="s", label="VQE (ideal simulator)"),
       "raw": dict(c="tab:red", ls="-", m="o", label="Noisy, no mitigation"),
       "rem": dict(c="tab:orange", ls="-", m="^", label="Noisy + readout mitigation"),
       "rem+zne": dict(c="tab:blue", ls="-", m="D", label="Noisy + REM + ZNE")}


def build_dataframe(sim, ideal, exact):
    rows = []
    for h, d in sim.items():
        for var, arr in d["res"].items():
            m, s = arr.mean(0), arr.std(0)
            rows.append(dict(h=h, setting=var, E=m[0], E_std=s[0], ZZnn=m[1], X=m[2], X_std=s[2], Cend=m[3], Cend_std=s[3]))
        rows.append(dict(h=h, setting="ideal VQE", E=ideal[h]["E"], E_std=0, ZZnn=np.nan, X=np.nan, X_std=0, Cend=np.nan, Cend_std=0))
        o = exact[h]["obs"]
        rows.append(dict(h=h, setting="exact", E=exact[h]["E"], E_std=0, ZZnn=o[0], X=o[1], X_std=0, Cend=o[2], Cend_std=0))
    df = pd.DataFrame(rows)
    df["E_err"] = [abs(r.E - exact[r.h]["E"]) for r in df.itertuples()]
    return df


def save_per_lambda(sim, path=None):
    path = path or C.RESULTS_DIR / "per_lambda.json"
    json.dump({str(h): {"raw": [p[0].tolist() for p in d["per_lam"]], "rem": [p[1].tolist() for p in d["per_lam"]]}
               for h, d in sim.items()}, open(path, "w"))


def load_per_lambda(path=None):
    path = path or C.RESULTS_DIR / "per_lambda.json"
    raw = json.load(open(path))
    return {float(h): dict(raw=np.array(v["raw"]), rem=np.array(v["rem"])) for h, v in raw.items()}


def load_hardware(path=None):
    path = path or C.RESULTS_DIR / "hardware_results.json"
    if not path.exists():
        return {}
    return {float(k): v for k, v in json.load(open(path)).items() if not k.startswith("_")}


def summary_table(df):
    def series(s, col):
        d = df[df.setting == s].sort_values("h")
        return d.h.values, d[col].values

    def crossover(s, col):
        x, y = series(s, col)
        return x[np.argmax(np.abs(np.gradient(y, x)))]

    rows = []
    for s in ["exact", "raw", "rem", "zne", "rem+zne"]:
        _, c = series(s, "Cend"); _, m = series(s, "X")
        is_ex = s == "exact"
        rows.append(dict(setting=s, h_cross_from_Cend=crossover(s, "Cend"), h_cross_from_X=crossover(s, "X"),
                         mean_abs_err_Cend=np.nan if is_ex else np.abs(c - series("exact", "Cend")[1]).mean(),
                         mean_abs_err_X=np.nan if is_ex else np.abs(m - series("exact", "X")[1]).mean(),
                         mean_abs_err_E=np.nan if is_ex else df[df.setting == s].E_err.mean()))
    return pd.DataFrame(rows).round(4)


def zne_ablation(per_lam, exact, factors=C.ZNE_FACTORS, n=C.N):
    rows = []
    for meth in ["linear", "richardson", "exp"]:
        errs = []
        for h, d in per_lam.items():
            Es = [energy_from_obs([extrapolate(factors, O[:, j], meth) for j in range(3)], h, n) for O in d["rem"]]
            errs.append(abs(np.mean(Es) - exact[h]["E"]))
        rows.append(dict(method=meth, mean_abs_E_err=np.mean(errs), max_abs_E_err=np.max(errs)))
    return pd.DataFrame(rows).round(4)


def plot_main(df, hw, path, n=C.N, shots=C.SHOTS, repeats=C.REPEATS, show=False):
    import matplotlib.pyplot as plt
    def series(s, col, err=None):
        d = df[df.setting == s].sort_values("h")
        return d.h.values, d[col].values, (d[err].values if err else None)

    fig, ax = plt.subplots(2, 2, figsize=(12, 9))
    panels = [("E", "E_std", "Ground-state energy per site", 0, n),
              ("X", "X_std", r"Transverse magnetization $\langle X\rangle$", 2, 1),
              ("Cend", "Cend_std", r"End-to-end correlation $\langle Z_1Z_N\rangle$ (order parameter)", 3, 1)]
    for a, (col, err, title, hw_idx, div) in zip(ax.flat[:3], panels):
        for s, st in STY.items():
            if s == "ideal VQE" and col != "E":
                continue
            x, y, e = series(s, col, err)
            a.errorbar(x, y / div, yerr=None if e is None else e / div, color=st["c"], ls=st["ls"], marker=st["m"],
                       ms=5, capsize=2, label=st["label"])
        for key, color, lab in [("mitigated", "tab:purple", "IBM hardware + mitigation"), ("raw", "tab:brown", "IBM hardware, raw")]:
            pts = [(h, v[key]) for h, v in sorted(hw.items()) if key in v]
            if pts:
                a.errorbar([p[0] for p in pts], [p[1]["vals"][hw_idx] / div for p in pts],
                           yerr=[p[1]["stds"][hw_idx] / div for p in pts], fmt="*", ms=13, color=color, capsize=3, label=lab)
        a.axvline(1.0, color="gray", ls=":", lw=1); a.set_xlabel("h / J"); a.set_title(title); a.grid(alpha=.3)
    ax[0, 0].legend(fontsize=8)
    a = ax[1, 1]
    for s in ["raw", "rem", "rem+zne"]:
        x, y, _ = series(s, "E_err"); a.semilogy(x, y, color=STY[s]["c"], marker=STY[s]["m"], label=STY[s]["label"])
    x, y, _ = series("ideal VQE", "E_err")
    a.semilogy(x, np.maximum(y, 1e-6), color=STY["ideal VQE"]["c"], ls="--", marker="s", label="VQE ansatz error only")
    a.axvline(1.0, color="gray", ls=":", lw=1)
    a.set_xlabel("h / J"); a.set_ylabel(r"$|E-E_{exact}|$"); a.set_title("Absolute energy error")
    a.legend(fontsize=8); a.grid(alpha=.3, which="both")
    plt.suptitle(f"1D TFIM, N={n}, {shots} shots x {repeats} repeats", y=1.0)
    plt.tight_layout(); plt.savefig(path, dpi=200)
    if show: plt.show()
    plt.close(fig)


def plot_zne(per_lam, exact, hc, path, factors=C.ZNE_FACTORS):
    import matplotlib.pyplot as plt
    O_rem = per_lam[hc]["rem"].mean(axis=0)
    names = [r"$\langle ZZ\rangle_{nn}$", r"$\langle X\rangle$", r"$C_{end}$"]
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    lam = np.linspace(0, max(factors) + .3, 100)
    for j, a in enumerate(ax):
        a.plot(factors, O_rem[:, j], "o", color="tab:orange", label="measured (+REM)")
        for meth, ls in [("linear", ":"), ("richardson", "-."), ("exp", "-")]:
            if meth == "exp":
                sl, ic = np.polyfit(factors, np.log(np.abs(O_rem[:, j])), 1)
                curve = np.sign(O_rem[0, j]) * np.exp(ic + sl * lam)
            else:
                curve = np.polyval(np.polyfit(factors, O_rem[:, j], 1 if meth == "linear" else 2), lam)
            a.plot(lam, curve, ls, label=meth)
            a.plot(0, extrapolate(factors, O_rem[:, j], meth), "x", color=a.lines[-1].get_color())
        a.axhline(exact[hc]["obs"][j], color="k", lw=1, label="exact")
        a.set_xlabel(r"noise scale $\lambda$"); a.set_title(names[j] + f"  (h={hc})"); a.grid(alpha=.3)
    ax[0].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(path, dpi=200); plt.close(fig)


def plot_noise_scan(ns, path, hc):
    import matplotlib.pyplot as plt
    plt.figure(figsize=(6, 4))
    for v in ["raw", "rem", "rem+zne"]:
        d = ns[ns.setting == v]
        plt.errorbar(d.noise_scale, d.E_err, yerr=d.E_std, marker="o", capsize=2, label=STY[v]["label"], color=STY[v]["c"])
    plt.xscale("log"); plt.yscale("log"); plt.xlabel("noise scale (1 = default)")
    plt.ylabel(r"$|E-E_{exact}|$ at h=%.1f" % hc); plt.legend(fontsize=8); plt.grid(alpha=.3, which="both")
    plt.tight_layout(); plt.savefig(path, dpi=200); plt.close()
