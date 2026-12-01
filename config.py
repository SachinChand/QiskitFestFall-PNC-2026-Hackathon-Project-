from pathlib import Path
import numpy as np

N = 4
J = 1.0
H_VALUES = np.round(np.linspace(0.2, 2.0, 10), 2)
HW_H = [0.4, 1.0, 1.6]

ANSATZ_REPS = 2
SEED = 1234

SHOTS = 8192
REPEATS = 5
ZNE_FACTORS = (1, 3, 5)
ZNE_METHOD = "exp"
NOISE_SOURCE = "custom"
NOISE_SCALE = 1.0

HW_SHOTS = 4096

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
RESULTS_DIR.mkdir(exist_ok=True)
