import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
HOME = Path(os.environ.get("RD_HOME", "/mnt/workspace/users/linxiao"))
DATA = HOME / "data/traj_robodojo"
EVO = HOME / "code/EmbodiedEvo"


def run_dir():
    path = Path(os.environ["RD_RUN"])
    if not path.is_absolute() or path.resolve().is_relative_to(REPO):
        raise ValueError("RD_RUN must be an absolute run directory outside the Slime checkout")
    return path.resolve()
