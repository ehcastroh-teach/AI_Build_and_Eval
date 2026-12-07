"""The end-to-end example's glue: it wires the repo's own loop, hooks, skill loader and graders together.

Nothing here re-implements a course module. The pieces come from build_eval:

  build_eval.agents.loop.run_agent       the agent loop
  build_eval.llm.get_client              replay (or live) client, with the privacy guard always on
  build_eval.hooks                       budget_guard, skill_script_allowlist, validate_tool_args, trace_logger
  build_eval.skills.loader               SkillSet and SkillWorld: progressive disclosure in three tools
  build_eval.evals.graders               text graders
  build_eval.skills.snapshot_graders     the Monday snapshot graders
  build_eval.evals.trace_graders         trace graders (grade_trace with an `expect` block)
  build_eval.evals.stats.wilson          the Wilson interval

Modules:
  paths        where everything lives
  agent        hooks, client, skills and the AgentConfig for one run
  contract     read the agent's reply: narrative and claims
  claims       check each claim against the script's numbers
  scorecard    run the graders and build the eval scorecard
  timeline     turn the trace into the "how this was made" timeline
  illustrative the scripted stand-in model that writes recorded/monday_dashboard.jsonl
"""
