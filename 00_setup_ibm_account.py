import argparse
import getpass

from qiskit_ibm_runtime import QiskitRuntimeService


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="skip saving, just test the connection")
    args = ap.parse_args()

    if not args.check:
        token = getpass.getpass("IBM Quantum API key (input hidden): ").strip()
        instance = input("Instance CRN or name (press Enter to skip): ").strip() or None
        QiskitRuntimeService.save_account(channel="ibm_quantum_platform", token=token, instance=instance,
                                          set_as_default=True, overwrite=True)
        print("Account saved.")

    service = QiskitRuntimeService()
    print("\nConnected. Available real devices:")
    for b in service.backends(simulator=False, operational=True):
        try:
            queue = b.status().pending_jobs
        except Exception:
            queue = "?"
        print(f"  {b.name:20s} {b.num_qubits:4d} qubits   pending jobs: {queue}")
    print("\nLeast busy:", service.least_busy(operational=True, simulator=False, min_num_qubits=4).name)


if __name__ == "__main__":
    main()
