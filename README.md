<h1 align="center">Claws: Cloning Atari Worlds</h1>

<p align="center"><b>Whole Atari games, running inside neural networks.</b><br>Learned from data. Exact, frame after frame.</p>

<p align="center">
  <a href="https://sailab.ai/cloning-atari-worlds/play/"><img alt="Play in your browser" src="https://img.shields.io/badge/%E2%96%B6_Play_in_your_browser-FFD23C?style=for-the-badge"></a>
  <a href="https://arxiv.org/abs/2612.13841"><img alt="Paper" src="https://img.shields.io/badge/Paper-2612.13841-0A0A0B?style=for-the-badge"></a>
  <a href="https://sailab.ai/cloning-atari-worlds/"><img alt="Project page" src="https://img.shields.io/badge/Project_page-0A0A0B?style=for-the-badge"></a>
  <a href="https://github.com/sailab-ai/claws/releases/tag/v0.1.0"><img alt="Weights" src="https://img.shields.io/badge/Weights-v0.1.0-0A0A0B?style=for-the-badge"></a>
</p>

<p align="center"><img src="docs/media/wall.webp" width="100%" alt="Sixteen Atari games, each running in a learned world model"></p>
<p align="center"><sub>Every screen on this wall is a neural world model.</sub></p>

World models used to come in two kinds: learned ones that drift, and exact ones that somebody wrote. **Claws is learned and
exact.** A Transformer watches a game's memory change, frame by frame, and learns to run it. No game code, no rules, only
transitions.

- **16,151 complete games without one wrong state.** 93.4% of 17,290 episodes, played by agents the model never saw.
- **99.999% exact** next-state predictions over **119 million frames** and 26 games.
- **Train inside, play outside.** Agents trained for 10 million steps in Claws score **101%** (median over 25 games) of
  agents trained in the real game, with no fine-tuning.

## Same actions. Same game.

<p align="center"><img src="docs/media/compare.webp" width="100%" alt="Boxing under the same actions: the original game and Claws stay identical, DIAMOND loses the state after 1.1 seconds and IRIS after 0.1 seconds"></p>

Other world models lose the game within seconds. Over 48 episodes of 12 games, the median time until the state is lost is
2.0 s for IRIS and 4.7 s for DIAMOND. **Claws keeps 47 of the 48 to the end.**

## 30 minutes. 108,000 frames. Zero state errors.

<p align="center"><img src="docs/media/seaquest.webp" width="760" alt="A full 30-minute game of Seaquest: original, Claws and their difference, which stays empty"></p>

One uncut game of Seaquest. Claws gets the first state and the actions, and predicts everything else from its own
predictions. 107,951 of the 108,000 rendered frames match the original pixel for pixel.

## Why it doesn't drift

Every step commits the state back to discrete bytes. A correct step leaves nothing behind for the next one to inherit, so
step 10,000 is as clean as step 1. A mistake is no longer slow decay. It is one transition you can point at, collect
data for, and fix. Training needs only single steps, and a plain 8-layer Transformer.

## Quick start

```bash
git clone https://github.com/sailab-ai/claws && cd claws
pip install -e '.[torch]'
python scripts/fetch.py --pixels
```

**Watch an agent live inside the network.** It sees only the learned world. The real game gets the same buttons and
plays alongside.

```bash
python -m claws.rl.watch --out upndown.gif      # original | Claws | pixels that differ
```

**Train your own agent in there**, then drop it into real Atari:

```bash
python -m claws.rl.ppo --game upndown --env wm --obs state --steps 10000000 --out runs/upndown
python -m claws.rl.evaluate --agent runs/upndown/agent.pt --games 64 --no-wm \
  --out runs/upndown/eval.json
```

**Clone a game yourself**, from data collection to a trained world model:

```bash
python -m claws.pipeline init --study runs/pong --game pong
bash scripts/run_study.sh runs/pong all
ARMS="selected d0" bash scripts/run_study.sh runs/pong final
```

Tested on Linux with Python 3.12 and PyTorch 2.9. Data collection uses the games that come with `ale-py`.

## Agents raised in Claws

All they ever saw was Claws. Then they played the real game.

| Game | Score in real Atari | Trained in real Atari | Weights |
|---|---:|---:|---|
| Up'n Down | **247,451** ± 5,510 | 248,931 ± 5,054 | world model, 3 agents, renderer |
| Kung-Fu Master | **40,983** ± 626 | 38,182 ± 2,068 | world model, 3 agents |
| H.E.R.O. | **15,495** ± 961 | 14,291 ± 332 | world model, 3 agents |
| Q*bert | **13,816** ± 1,024 | 14,538 ± 488 | world model, 3 agents |

<sub>10M agent steps, 3 seeds, 64 full games per seed, mean ± standard error. Per-game returns:
<a href="records/state_ppo.json">records/state_ppo.json</a>; <code>python scripts/summary.py</code> recomputes the scores.</sub>

## 19 games, one recipe

| Runs from its own predictions | Also reads a hardware register each frame |
|---|---|
| Asterix, Bank Heist, Boxing, Breakout, Chopper Command, Crazy Climber, Freeway, Frostbite, Gopher, Kangaroo, Pong, Private Eye, Seaquest, Up'n Down | Alien, H.E.R.O., Krull, Kung-Fu Master, Q*bert |

These work with stock `ale-py`. The paper's other seven games need a patched emulator and are not in this release.
[How the numbers are measured](docs/evaluation.md) covers the inputs, protocols and game coverage.

## Go deeper

- [World models](docs/world-models.md): the data, training and selection pipeline
- [Agents](docs/agents.md): PPO from state or pixels, in Claws or in Atari
- [Renderers](docs/renderers.md): from memory bytes to exact screens
- [Evaluation](docs/evaluation.md): protocols and coverage

## Citation

```bibtex
@misc{xia2026cloning,
  title         = {Cloning Atari Worlds: Learning Games in the Weights},
  author        = {Zaishuo Xia and Shawheen Naderi and Weyl Lu and Yubei Chen},
  year          = {2026},
  eprint        = {2612.13841},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2612.13841}
}
```

Code and weights: [GPL-2.0](LICENSE). Built on the [Arcade Learning Environment](https://github.com/Farama-Foundation/Arcade-Learning-Environment);
credits in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
