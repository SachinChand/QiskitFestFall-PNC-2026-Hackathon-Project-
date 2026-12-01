**Noise-resilient VQE and error mitigation for the 1D transverse-field Ising model, built with Qiskit**

> Quantum Hackathon project · Qiskit · VQE · Aer noise models · Zero-noise extrapolation · IBM Quantum hardware
> Author: `Sachin Chand` · Affiliation: `Kathmandu University', Applied Physics` · Date: December 2026

![Main results](results/fig_main.png)

---

## 1. Project overview

The **transverse-field Ising model (TFIM)** is a textbook model of a quantum phase transition:

```
H = -J Σ Z_i Z_{i+1}  -  h Σ X_i
```

For `h/J < 1` the chain is an ordered ferromagnet, for `h/J > 1` a disordered paramagnet, and the infinite chain has a quantum critical point at `h/J = 1`. Simulating quantum materials like this is one of the most important near-term uses of quantum computers, but today's devices are noisy.

**Research question.** With realistic hardware noise, can the Variational Quantum Eigensolver (VQE) still reveal the phase transition, and how much of the physics can error mitigation recover?

The focus is on whether the **physics** survives (energy, magnetization and the order-parameter correlator across the transition), not only on a single energy number.

## 2. Methodology

| Step | What is done | Workshop topic |
|---|---|---|
| 1 | Exact diagonalization (NumPy, N = 4) gives the reference energy, ⟨X⟩, ⟨ZZ⟩, end-to-end correlation C_end = ⟨Z₁Z_N⟩ and entanglement entropy. | – |
| 2 | **Ansatz:** `RealAmplitudes` (Ry layers + linear CNOT chain), 2 repetitions, 12 parameters. The TFIM ground state is real, so this is expressive enough and keeps the circuit shallow. | W1 circuits |
| 3 | **Ideal VQE:** exact statevector energy + classical optimizer (BFGS, best of several random starts) for 10 values of h/J in [0.2, 2.0]. | W4 VQE |
| 4 | **Noise model (Aer):** T1 = 100 µs, T2 = 80 µs thermal relaxation, depolarizing gate errors (1q 2·10⁻⁴, CX 3·10⁻³), asymmetric readout error (1 % / 2.5 %), virtual RZ. Optional: calibration snapshot of an IBM device (`FakeSherbrooke`). | W2 noise, Aer |
| 5 | **Readout error mitigation (REM):** calibrate the assignment matrix, invert it. | W3 mitigation |
| 6 | **Zero-noise extrapolation (ZNE):** global unitary folding `U → U(U†U)^k` at noise scales 1, 3, 5, then extrapolate (linear, Richardson, or exponential with asymptote 0). Each observable is extrapolated separately and the energy is rebuilt from them. | W3 mitigation |
| 7 | **Real IBM hardware:** the optimized parameters are *evaluated* (not trained) at h/J = 0.4, 1.0, 1.6 via Qiskit Runtime `EstimatorV2`, once raw and once with resilience level 2 (TREX measurement mitigation + ZNE + gate twirling + dynamical decoupling). | W2 + W3 + W4 |

Training on the simulator and evaluating on hardware saves scarce QPU time. Only two circuits (Z basis and X basis) are needed per noise level, because all `ZZ` terms are diagonal in the Z basis and all `X` terms are diagonal after a Hadamard layer.

## 3. Repository structure

```
tfim-vqe/
├── README.md
├── requirements.txt            
├── pyproject.toml             
├── LICENSE
├── src/tfim_vqe/
│   ├── config.py             
│   ├── hamiltonian.py         
│   ├── ansatz.py               
│   ├── vqe.py                  
│   ├── noise.py                
│   ├── mitigation.py           
│   ├── hardware.py             
│   └── analysis.py             
├── scripts/
│   ├── 00_setup_ibm_account.py 
│   ├── 01_run_ideal_vqe.py     
│   ├── 02_run_noisy_simulation.py   
│   ├── 03_run_hardware.py      
│   └── 04_make_plots.py        
├── notebooks/tfim_vqe_noise_standalone.ipynb   
├── tests/test_basic.py         
├── results/                    
└── .vscode/                    
```

## 4. Installation (VS Code)

Requires Python 3.10 or newer.

1. Open the folder in VS Code (`File → Open Folder…`).
2. Open a terminal (`Terminal → New Terminal`) and create an environment:
   ```bash
   python -m venv .venv
   pip install -r requirements.txt
   ```
   Activate the environment before `pip install`: `.venv\Scripts\Activate.ps1` (Windows PowerShell), `.venv\Scripts\activate.bat` (Windows cmd) or `source .venv/bin/activate` (macOS / Linux).
3. Select the interpreter: `Ctrl+Shift+P → Python: Select Interpreter →` choose `.venv`.
4. Check the install:
   ```bash
   python -m pytest -q tests
   ```
   You should see `5 passed`.
5. Optional: `pip install -e .` so the package is importable from anywhere. Not required, because the scripts add `src/` to the path themselves.

VS Code also lists ready-made run configurations (`Run and Debug` panel) for every script.

## 5. Running the project

### Simulation (no IBM account needed)

```bash
python scripts/01_run_ideal_vqe.py
python scripts/02_run_noisy_simulation.py --noise-scan
python scripts/04_make_plots.py
```

The first script runs the exact reference and the ideal VQE (about 2 minutes). The second runs the noisy simulation with REM and ZNE (seconds). The third writes the figures and tables to `results/`.

Useful options for step 2: `--quick`, `--shots 4096`, `--repeats 10`, `--zne-method linear|richardson|exp`, `--noise-scale 2.0`, `--noise-source fake_backend`.

### Real IBM hardware

1. Create an IBM Quantum account at <https://quantum.cloud.ibm.com>, copy your **API key** and your **instance CRN** from the dashboard.
2. Save them once (the token is stored by Qiskit in `~/.qiskit/`, outside this repository, and typed hidden):
   ```bash
   python scripts/00_setup_ibm_account.py
   python scripts/00_setup_ibm_account.py --check
   ```
   The second command only tests the connection and lists the devices.
3. Test the whole hardware code path locally on a fake device first (no account, no queue):
   ```bash
   python scripts/03_run_hardware.py --dry-run
   ```
4. Submit to the real device. Queues can be long, so submit now and collect later:
   ```bash
   python scripts/03_run_hardware.py --submit-only
   python scripts/03_run_hardware.py --collect
   python scripts/04_make_plots.py
   ```
   `--submit-only` saves the job ids to `results/hardware_jobs.json`, `--collect` downloads the results later from any session, and the plot script then adds the hardware points (stars) to the figures. Or in one blocking call: `python scripts/03_run_hardware.py`. Pick a device with `--backend ibm_<name>` (default: least busy).

The free (Open) plan has limited QPU minutes per month. This project submits **two jobs of three circuits each**, which is small, but check your remaining allowance in the IBM dashboard.

Never commit your API key. `.gitignore` already excludes common credential file names; do not paste a token into any script.

## 6. Results (simulation)

Settings: N = 4, 10 values of h/J, 8192 shots × 5 repeats (error bars are the standard deviation over repeats). Raw numbers in `results/sweep_simulation.csv` and `results/summary_table.csv`.

**Energy error |E − E_exact|, averaged over h/J**

| Setting | Mean error | Range over h/J |
|---|---|---|
| Ideal VQE (ansatz limit, no noise) | < 3·10⁻⁴ | – |
| Noisy, no mitigation | 0.33 | 0.24 – 0.43 |
| + readout mitigation (REM) | 0.15 | 0.08 – 0.24 |
| + ZNE only | 0.18 | 0.14 – 0.20 |
| **+ REM + ZNE** | **0.011** | 0.001 – 0.032 |

**Physics observables, mean absolute error over h/J**

| Setting | ⟨X⟩ | C_end = ⟨Z₁Z_N⟩ |
|---|---|---|
| Noisy, no mitigation | 0.032 | 0.045 |
| + REM | 0.021 | 0.023 |
| + REM + ZNE | 0.002 | 0.007 |

**Findings**

* Noise biases the energy towards 0 (the value of the maximally mixed state) and suppresses the correlations, so the ordered phase looks *less ordered* than it is.
* Neither technique alone is enough: REM fixes readout error only, ZNE needs clean readout to extrapolate well. Together they recover the energy to about 1 % and the order-parameter curve to within about 0.01.
* The exponential extrapolator with asymptote 0 beats linear and Richardson here (mean energy error 0.011 vs 0.018 and 0.026; `results/fig_zne.png`). This relies on the noise driving observables towards their maximally mixed value, which holds well for depolarizing-type noise but is an assumption.
* With noise strength scaled from 0.25× to 4× (`results/fig_noise_scan.png`, h/J = 1), the raw energy error grows roughly linearly from 0.08 to 0.96, while REM + ZNE stays at about 0.005 – 0.009, below its own shot-noise scatter (about 0.03 per run). The price of mitigation is 3× more circuits, circuits up to 5× deeper and a larger statistical error (about 0.035 vs 0.022 per run).
* For N = 4 the "transition" is a smooth crossover, and with a 0.2-wide h grid the location of the steepest change is the same (h/J ≈ 0.6 from C_end) for every setting. So the data show that mitigation restores the *shape and magnitude* of the curves, not that noise shifts the critical point.

### Hardware results

`The results and plot of the output are explained and placed in result. json and Csv files.`

## 7. Honest limitations

* **N = 4 is solvable exactly on a laptop.** This project demonstrates a method and a noise study, not quantum advantage.
* The ideal-VQE stage computes energies from the exact statevector (the standard way to simulate VQE); the noisy stages sample shots from the circuits.
* The noise model uses typical IBM-like values that were chosen, not measured. The mitigation numbers above apply to that model, and real hardware will show larger residual errors. Use `--noise-source fake_backend` for a calibration snapshot of a real device.
* ZNE assumes smooth, monotonic noise dependence and amplifies shot noise.
* Hardware points are few (3 fields) because QPU time is limited.

## 8. Possible extensions

N = 6 or 8, training VQE directly under noise, a Hamiltonian-variational ansatz, probabilistic error cancellation (PEC), finite-size scaling with exact simulation, or the XXZ / Heisenberg models.

## 9. References

* Qiskit documentation: <https://docs.quantum.ibm.com/>
* IBM Quantum Learning: <https://learning.quantum.ibm.com/>
* Error mitigation and suppression techniques: <https://quantum.cloud.ibm.com/docs/en/guides/error-mitigation-and-suppression-techniques>
* Qiskit Nature: <https://github.com/qiskit-community/qiskit-nature>
* A. Peruzzo et al., *A variational eigenvalue solver on a photonic quantum processor*, Nat. Commun. 5, 4213 (2014).
* K. Temme, S. Bravyi, J. Gambetta, *Error mitigation for short-depth quantum circuits*, Phys. Rev. Lett. 119, 180509 (2017).
* S. Sachdev, *Quantum Phase Transitions*, Cambridge University Press.

## License

MIT, see `LICENSE`.
