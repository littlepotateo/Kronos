"""Create a virtual environment, then convert, train and evaluate XAUUSD in one command.

    python finetune_csv/run_xauusd.py path/to/mt5_export.csv
"""
import argparse
import os
import shutil
import subprocess
import sys
import venv
from pathlib import Path

HERE = Path(__file__).resolve().parent
VENV = HERE.parent / ".venv"
CUDA_INDEX = "https://download.pytorch.org/whl/cu126"


def check_python(version):
    if not (3, 10) <= tuple(version[:2]) <= (3, 12):
        raise SystemExit(f"Python {version[0]}.{version[1]} found. Run this with Python 3.10 to 3.12.")


def build_steps(python, source, config, windows, gpu):
    steps = []
    if windows and gpu:  # the default torch package for Windows is CPU only
        steps.append([python, "-m", "pip", "install", "torch", "--index-url", CUDA_INDEX])
    steps += [
        [python, "-m", "pip", "install", "-r", str(HERE.parent / "requirements.txt"), "pyyaml"],
        [python, "prepare_xauusd.py", source, "data/xauusd_m15.csv"],
        [python, "train_sequential.py", "--config", config],
        [python, "evaluate_forecast.py", "--config", config],
    ]
    return steps


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", help="MT5 export of XAUUSD M15 bars")
    parser.add_argument("--config", default=str(HERE / "configs" / "config_xauusd_m15.yaml"))
    args = parser.parse_args()

    check_python(sys.version_info)
    source, config = Path(args.source).resolve(), Path(args.config).resolve()
    for path in (source, config):
        if not path.is_file():
            raise SystemExit(f"File not found: {path}")

    windows = os.name == "nt"
    python = VENV / ("Scripts/python.exe" if windows else "bin/python")
    if not python.exists():
        print(f"Creating virtual environment in {VENV}", flush=True)
        venv.create(VENV, with_pip=True)

    gpu = shutil.which("nvidia-smi") is not None
    if not gpu:
        print("No NVIDIA GPU found: training will run on the CPU and be very slow.", flush=True)

    for step in build_steps(str(python), str(source), str(config), windows, gpu):
        print("\n> " + " ".join(step), flush=True)
        if subprocess.run(step, cwd=HERE).returncode:
            raise SystemExit("Stopped: the step above failed.")


if __name__ == "__main__":
    main()
