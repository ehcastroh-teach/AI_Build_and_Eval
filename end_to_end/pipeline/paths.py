"""Where everything in the end-to-end example lives. pathlib only, so it works the same on Windows and macOS."""
from __future__ import annotations

from pathlib import Path

from build_eval.config import REPO_ROOT

HERE = Path(__file__).resolve().parent.parent          # the end_to_end folder
PROMPT_FILE = HERE / "prompt.txt"                       # the request: edit this one
SYSTEM_FILE = HERE / "prompts" / "system.txt"           # Reggie's standing instructions
SKILLS_DIR = HERE / "skills"
SKILL_NAME = "ames_market_dashboard"
SKILL_DIR = SKILLS_DIR / SKILL_NAME
DATA_FILE = HERE / "data" / "ames.csv"
RECORDED_DIR = HERE / "recorded"
OUT_DIR = HERE / "out"
WORK_DIR = OUT_DIR / "work"                             # scratch: the agent's bundle lands here (git-ignored)
LIVE_OUT_DIR = OUT_DIR / "live"                         # a --live run writes here (git-ignored)

EXPERIMENT = "monday_dashboard"                         # recorded/monday_dashboard.jsonl
ITEM_ID = "monday/dashboard"
TRIAL = 0

# Files the pipeline writes into its output folder.
BUNDLE_NAME = "bundle.json"
RUN_NAME = "run.json"
EVALS_NAME = "evals.json"
DASHBOARD_NAME = "dashboard.html"


def rel(path: Path) -> str:
    """A path as the agent writes it: relative to the repository root, with forward slashes."""
    return Path(path).resolve().relative_to(REPO_ROOT).as_posix()


def read_text(path: Path) -> str:
    """Read a text file the way a student's editor may have saved it: BOM and Windows line endings removed."""
    return Path(path).read_text(encoding="utf-8-sig").replace("\r\n", "\n").strip()
