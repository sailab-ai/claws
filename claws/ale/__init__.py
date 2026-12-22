"""Exact ALE state: snapshot encoding (state.py), the one adapter for every game (game.py, specs/*.json) and the
tools that find a spec's live fields (audit.py: sampled elimination; repair.py: exhaustive per-frame check).
"""
from .game import AleGame, games, load_game

__all__ = ['AleGame', 'games', 'load_game']
