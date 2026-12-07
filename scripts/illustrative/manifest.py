"""Build recordings/MANIFEST.json: one entry per recording file, plus a whole-manifest provenance line.

WHY: the Setup cell of every notebook reads the manifest to decide whether to show the red
ILLUSTRATIVE banner (build_eval.config.manifest_status). The manifest is rebuilt from the files
themselves, so it can never disagree with them. The generator and the owner's recorder both call
`rebuild_manifest`.

Shape:
  {"generated_at": "2026-12-07", "provenance": "illustrative" | "real" | "mixed" | "none",
   "files": [{"path": "01_prompting_with_gemini/reggie.jsonl", "records": 252,
              "sha256": "...", "provenance": ["illustrative"], "generated_at": "2026-12-07"}]}
Files are sorted by path, so the output is byte-stable.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from build_eval.llm.replay import load_records

MANIFEST_NAME = "MANIFEST.json"


def summarize_file(file: Path, root: Path, generated_at: str) -> dict:
    """One manifest entry: path (forward slashes), record count, SHA-256 of the bytes, provenance set."""
    records = load_records(file)
    provenance = sorted({str(r.get("provenance")) for r in records})
    return {
        "path": file.relative_to(root).as_posix(),
        "records": len(records),
        "sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
        "provenance": provenance,
        "generated_at": generated_at,
    }


def summary_provenance(files: list[dict]) -> str:
    """'illustrative', 'real', 'mixed' (both kinds present) or 'none' (no files)."""
    kinds = {kind for entry in files for kind in entry["provenance"]}
    if not kinds:
        return "none"
    if kinds == {"illustrative"}:
        return "illustrative"
    if kinds == {"real"}:
        return "real"
    return "mixed"


def rebuild_manifest(recordings_dir: Path, generated_at: str) -> dict:
    """Read every .jsonl under recordings_dir and return the manifest dict (nothing is written)."""
    root = Path(recordings_dir)
    files = [summarize_file(f, root, generated_at) for f in sorted(root.rglob("*.jsonl"))]
    return {"generated_at": generated_at, "provenance": summary_provenance(files), "files": files}


def write_manifest(recordings_dir: Path, generated_at: str) -> Path:
    """Rebuild the manifest and write it to <recordings_dir>/MANIFEST.json (UTF-8, LF, trailing newline)."""
    manifest = rebuild_manifest(recordings_dir, generated_at)
    target = Path(recordings_dir) / MANIFEST_NAME
    text = json.dumps(manifest, indent=2, ensure_ascii=True) + "\n"
    with target.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    return target
