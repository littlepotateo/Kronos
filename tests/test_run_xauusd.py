import sys
from pathlib import Path

import pytest

sys.path.append(str(Path(__file__).resolve().parents[1] / "finetune_csv"))

from run_xauusd import CUDA_INDEX, build_steps, check_python


def test_steps_install_then_convert_train_and_evaluate_with_the_venv_python():
    steps = build_steps("venv-python", "export.csv", "cfg.yaml", windows=False, gpu=True)

    assert all(step[0] == "venv-python" for step in steps)
    assert [step[1:4] for step in steps[:1]] == [["-m", "pip", "install"]]
    assert [step[1] for step in steps[1:]] == ["prepare_xauusd.py", "train_sequential.py", "evaluate_forecast.py"]
    assert steps[1][2:] == ["export.csv", "data/xauusd_m15.csv"]
    assert steps[2][2:] == steps[3][2:] == ["--config", "cfg.yaml"]


def test_windows_with_an_nvidia_gpu_installs_the_cuda_build_of_torch_first():
    # The default torch package for Windows cannot use the GPU.
    steps = build_steps("venv-python", "export.csv", "cfg.yaml", windows=True, gpu=True)

    assert steps[0] == ["venv-python", "-m", "pip", "install", "torch", "--index-url", CUDA_INDEX]
    assert len(steps) == 5


@pytest.mark.parametrize("version", [(3, 9), (3, 13)])
def test_rejects_a_python_the_pinned_packages_do_not_support(version):
    with pytest.raises(SystemExit, match="3.10 to 3.12"):
        check_python(version)


def test_accepts_python_3_11():
    check_python((3, 11))
