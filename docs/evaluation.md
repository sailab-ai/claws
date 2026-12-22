# How the numbers are measured

**Whole-episode exactness.** An episode counts only if every predicted state byte is right on every frame, from the start to
game over or 20,000 frames. A model that is right on 99.9% of frames would finish a median-length episode less than 0.2% of the
time. The 17,290 external episodes come from four agent families that contributed no training data: DIAMOND, IRIS, DQN and PPO.
On 6,656 held-out episodes of our own data-collection policy, 6,305 are exact (94.7%).

**Runtime inputs.** In 14 of the 26 games the model runs on its own predictions alone. The other 12 also read a few values
per frame that lie outside the game's memory: collision and video-chip registers, or random draws. Evaluation supplies them from the
recording; agent training supplies them from an emulator that receives the same actions.

**Comparison with DIAMOND and IRIS.** Twelve games, four episodes each, under the actions of DIAMOND's agent, up to 2,500 agent steps.
DIAMOND and IRIS use their published Atari-100k checkpoints. The state counts as lost at the first of 8 consecutive wrong
agent steps, read from memory for Claws and by a probe trained on real frames for the pixel models. An episode in which the state is never lost
counts with its full length.

**The 30-minute game.** Seaquest under the actions of a held-out C51 agent, without the 20,000-frame limit. The final score is 24,460.

**Agents.** PPO with CleanRL's Atari settings, 10M agent steps. Scores are full games with ALE's own reward. The 101% is the
median over 25 games of the score above random play, relative to agents trained in the emulator (95% CI 97% to 103%). In
training, reward, lives and game over are read from the predicted bytes with
[ALE's per-game rules](../claws/rl/readouts.py).

The Asterix curve in the README is PPO from pixels: every 1M steps, 32 full games in real Atari, mean of seeds 0 to 2. The screens
beside it show one agent playing in Claws at two checkpoints.

## Coverage

What a model gets wrong follows what its data covers, which is the paper's central finding and the reason for the
[selection pipeline](world-models.md). Two things to know when you go beyond the evaluated setting:

- Unusual play reaches rarer transitions. Under random held buttons, the released H.E.R.O. model stays exact in 5 of 8 games
  over 1,500 agent steps. `python -m claws.rl.lockstep` measures this for any policy.
- Seven games have a level range (`scope` in [claws/ale/specs](../claws/ale/specs)): Alien, Asterix, Chopper Command, H.E.R.O.,
  Kung-Fu Master, Q*bert and Seaquest. Data collection and world-model evaluation end where a game leaves it. Agent
  scores are full games.

## Released weights

The released models are the paper's. They were trained over several rounds of targeted data collection, which differed between games. The pipeline
in this repository is the common recipe behind them.
