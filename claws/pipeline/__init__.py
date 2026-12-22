"""The data pipeline: one recipe for every game (protocol.py), stage by stage.

  bank      independent games from reset per split (train / dev / final), played by the planner
  roots     frozen start states drawn from the bank
  rollouts  within-rollout policy switching from every root, replay-verified
  closure   target-byte selection on the frozen rollouts
  dataset   model arrays (x, y, a, k, full state, lineage) and the transition-conflict check
  catalog   D0 coverage and pool eligibility; score / merge: confidence of a D0-only teacher on the pool
  choose    selection of pool states; expand: every legal action of each selected state
  train     teacher / screen / final runs (torchrun), with automatic dev/final evaluation; report: RESULTS.md

Every stage is idempotent and refuses to overwrite frozen outputs. CLI: python -m claws.pipeline --help;
scripts/run_study.sh runs whole phases.
"""
