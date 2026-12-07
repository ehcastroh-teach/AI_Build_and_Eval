"""The skills experiment (notebook 05), as code a notebook, a script and the recordings builder all share.

WHY: the ON arm and the OFF arm of the snapshot experiment must be built the same way everywhere. If the
generator, the notebook and run_eval.py each wrote their own system prompt or tool list, a replay would find a
different request and stop with "You changed the prompt or tools". So the recipe lives here, once.

  ON   the assistant sees ONE skill (ames_market_snapshot): its name and description in the system prompt, and the
       three skill tools (load_skill, read_skill_file, run_skill_script). The model must choose to load it.
  OFF  the assistant sees no skill and gets one generic tool, aggregate(column, stat, filters, group_by).

ON against OFF is a bundled treatment (skill text and scripts together versus one generic tool); that is the
point of the lesson, and also its limit. `snapshot_skillset()` lists only the Ames skill, so the homework skills
sitting in skills/ never change this experiment's requests.

    config = snapshot_config("on")
    trace = run_agent(client, snapshot_world("on"), experiment=SNAPSHOT_EXPERIMENT, item_id="on/T1", trial=0,
                      model=settings.under_test, user_message=task["prompt"], config=config)
"""
from __future__ import annotations

from build_eval.agents.loop import AgentConfig
from build_eval.prompting.templates import load_prompt
from build_eval.skills.loader import SkillSet, SkillWorld, aggregate_tool_declaration, skill_tool_declarations

SNAPSHOT_EXPERIMENT = "05_skills_as_folders/snapshot"
SKILL_NAME = "ames_market_snapshot"
ARMS = ("on", "off")
MAX_TURNS = 6


def snapshot_skillset() -> SkillSet:
    """The skills the ON arm can see: only the Ames snapshot skill."""
    skills = SkillSet()
    skills.skills = {name: info for name, info in skills.skills.items() if name == SKILL_NAME}
    return skills


def snapshot_system(arm: str, skills: SkillSet | None = None) -> str:
    """The system prompt of one arm: the shared text, plus the skill list for the ON arm."""
    _check_arm(arm)
    base = load_prompt("prompts/skills/snapshot.txt")
    if arm == "off":
        return base
    return base + "\n\n" + (skills or snapshot_skillset()).system_block()


def snapshot_world(arm: str) -> SkillWorld:
    """The sandbox for one run of one arm (the ON arm reads the skill's real scripts and files)."""
    _check_arm(arm)
    return SkillWorld(snapshot_skillset(), arm="on") if arm == "on" else SkillWorld(arm="off")


def snapshot_config(arm: str) -> AgentConfig:
    """The AgentConfig of one arm: the arm's system prompt and tools, six turns, no other options."""
    _check_arm(arm)
    tools = skill_tool_declarations() if arm == "on" else [aggregate_tool_declaration()]
    return AgentConfig(system=snapshot_system(arm), tools=tools, max_turns=MAX_TURNS)


def _check_arm(arm: str) -> None:
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {list(ARMS)}, got {arm!r}")
