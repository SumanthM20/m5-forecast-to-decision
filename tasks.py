"""Cross-platform task runner (works without make): python tasks.py <task>

setup     create .venv and install requirements
data      raw CSVs -> parquet
tune      choose LightGBM settings on the calibration window (optional)
train     backtest all models and save forecasts
evaluate  accuracy, interval coverage, inventory simulation, figures
test      ruff + pytest
all       data, train, evaluate
"""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV_PY = ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
PY = str(VENV_PY if VENV_PY.exists() else sys.executable)


def run(*args: str) -> None:
    subprocess.run(args, cwd=ROOT, check=True)


def setup() -> None:
    run(sys.executable, "-m", "venv", ".venv")
    run(str(VENV_PY), "-m", "pip", "install", "-r", "requirements.txt")


STEPS = {
    "data": [["src.data"]],
    "tune": [["src.tune"]],
    "train": [["src.backtest", "train"]],
    "evaluate": [["src.backtest", "evaluate"], ["src.inventory"], ["src.figures"]],
    "test": [["ruff", "check", "."], ["pytest", "-q"]],
}
STEPS["all"] = STEPS["data"] + STEPS["train"] + STEPS["evaluate"]

if __name__ == "__main__":
    task = sys.argv[1] if len(sys.argv) == 2 else ""
    if task == "setup":
        setup()
    elif task in STEPS:
        for step in STEPS[task]:
            run(PY, "-m", *step)
    else:
        sys.exit(__doc__)
