import argparse, json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from tfim_vqe import config as C
from tfim_vqe import hardware as hw
from tfim_vqe.ansatz import make_ansatz
from tfim_vqe.vqe import load_ideal


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", default=None, help="device name (default: least busy)")
    ap.add_argument("--dry-run", action="store_true", help="local fake device, no IBM account needed")
    ap.add_argument("--submit-only", action="store_true")
    ap.add_argument("--collect", action="store_true", help="retrieve results of jobs saved by --submit-only")
    ap.add_argument("--shots", type=int, default=C.HW_SHOTS)
    ap.add_argument("--reps", type=int, default=C.ANSATZ_REPS)
    args = ap.parse_args()

    if args.collect:
        meta = json.load(open(C.RESULTS_DIR / "hardware_jobs.json"))
        service = hw.get_service()
        _, path = hw.collect(meta["jobs"], meta["h_values"], backend_name=meta["backend"], service=service)
        print("saved", path, "\nNext: python scripts/04_make_plots.py")
        return

    ansatz = make_ansatz(C.N, args.reps)
    ideal = load_ideal()
    if args.dry_run:
        backend, mode = hw.dry_run_backend()
        service = None
    else:
        service = hw.get_service()
        backend = hw.select_backend(service, args.backend)
        mode = backend
    print("using backend:", backend.name)

    jobs = hw.submit(ansatz, ideal, backend, mode, dry_run=args.dry_run, shots=args.shots)
    if args.submit_only:
        print("saved", hw.save_job_ids(jobs, backend.name))
        print("Later run:  python scripts/03_run_hardware.py --collect")
        return
    out_path = C.RESULTS_DIR / "hardware_results_dryrun.json" if args.dry_run else None
    out, path = hw.collect(jobs, backend_name=backend.name, out_path=out_path)
    print("saved", path)
    if not args.dry_run:
        print("Next: python scripts/04_make_plots.py")


if __name__ == "__main__":
    main()
