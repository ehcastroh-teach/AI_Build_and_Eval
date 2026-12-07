"""The homework track: illustrative recordings for the Corkscrew (wine shop) and Greenhouse (iris nursery) homeworks.

WHY: scripts/make_illustrative_recordings.py loads scripts/illustrative/<track>.py for every track in recordings/plan.toml.
This file is the entry point of the "homework" track. The work is split by kind of experiment, and each module registers
its own builders when it is imported:

  hw_prompts   prompting_with_gemini_homework/*      one model call per reply, templated by failure mode
  hw_agents    agents_tool_loop_homework/*, hooks_and_guardrails_homework/*
                                                      the REAL run_agent over the REAL Corkscrew and Greenhouse worlds
  hw_skills    skills_as_folders_homework/*            skill ON and OFF runs, and the trigger tests
  hw_judge     llm_judge_calibration_homework/*        judge verdicts on replies of the experiments above, plus the
                                                      reference label files in labels/ (see build_eval/homework/judge.py)

Nothing here calls a model or a network. Every record is marked illustrative.
"""
from __future__ import annotations

from illustrative import hw_agents, hw_judge, hw_prompts, hw_skills  # noqa: F401  (importing registers the builders)
