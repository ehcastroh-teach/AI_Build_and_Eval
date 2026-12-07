"""Helpers the homework notebooks share: Corkscrew (wine shop) and Greenhouse (iris nursery).

WHY a package of its own: each homework repeats a lesson on a second dataset, so the same few jobs come up
again and again (build the prompt, read the reply, grade a run, set up a skill, load the reference labels).
They live here once, so a notebook cell stays short and the recordings made for the homework can be replayed
with exactly the request a student builds.

    from build_eval.homework import prompts, agents, skills, judge

  prompts   build_messages(scenario, version, task), extract_answer(text), grade_reply(...)
  agents    agent_config(scenario, arm), make_world(scenario, task_id), grade_run(...), rule_results(...)
  skills    HomeworkSkillWorld(scenario, arm), skill_config(...), trigger_request(...), grade_skill_reply(...)
  judge     RUBRICS, load_items(scenario), load_reference_labels(scenario), item_text(row)

The two scenarios are "corkscrew" and "greenhouse". Nothing here calls a model.
"""
from __future__ import annotations

SCENARIOS = ("corkscrew", "greenhouse")
