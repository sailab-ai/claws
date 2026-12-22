"""Recompute the released agents' ALE scores from the per-game returns (standard library only)."""
import json
from math import sqrt
from pathlib import Path
from statistics import mean, stdev

RECORDS = Path(__file__).resolve().parents[1] / 'records' / 'state_ppo.json'

print('PPO on the predicted state, trained in Claws and evaluated in ALE: mean +- SE over 3 seeds, 64 games each.')
for game, runs in json.loads(RECORDS.read_text()).items():
    scores = [mean(run['ale_returns']) for run in runs]
    print(f'{game:<14} {mean(scores):10,.0f} +- {stdev(scores) / sqrt(len(scores)):6,.0f}')
