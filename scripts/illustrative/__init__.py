"""Builders for illustrative recordings (made-up model replies, clearly marked). See core.py for the recipe.

`scripts/make_illustrative_recordings.py` puts the repo root and this scripts/ folder on sys.path,
so `import illustrative` works under `uv run python scripts/...` with nothing installed.
"""

from illustrative.core import (  # noqa: F401
    API_SURFACE,
    MODEL_ID,
    PROVENANCE,
    RECORDED_AT,
    REGISTRY,
    SDK_VERSION,
    SEED,
    PlanEntry,
    cell_rng,
    illustrative_record,
    load_builders,
    load_plan,
    plausible_latency_ms,
    register,
    rough_tokens,
)
from illustrative.manifest import rebuild_manifest, write_manifest  # noqa: F401
