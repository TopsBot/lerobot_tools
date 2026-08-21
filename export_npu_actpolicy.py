from pathlib import Path
import runpy
import sys

_ACT = Path(__file__).resolve().parent / "models" / "act"
sys.path.insert(0, str(_ACT))
runpy.run_path(str(_ACT / "export_npu_actpolicy.py"), run_name="__main__")
