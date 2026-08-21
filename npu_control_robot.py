from pathlib import Path
import runpy
import sys

_ROOT = Path(__file__).resolve().parent
_MODELS = _ROOT / "models"
_ACT = _MODELS / "act"
sys.path.insert(0, str(_MODELS))
sys.path.insert(0, str(_ACT))
runpy.run_path(str(_ACT / "npu_control_robot.py"), run_name="__main__")
