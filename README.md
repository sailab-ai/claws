<h1 align="center">Claws</h1>

<p align="center"><a href="https://sailab.ai/cloning-atari-worlds/play/"><img src="docs/media/hero.webp" width="100%" alt="Cloning Atari Worlds. Sixteen Atari games, each running in a neural world model"></a></p>

<p align="center">
  <a href="https://sailab.ai/cloning-atari-worlds/play/"><img src="docs/media/btn-play.png" height="42" alt="Play live"></a>&nbsp;
  <a href="https://arxiv.org/abs/2612.13841"><img src="docs/media/btn-paper.png" height="42" alt="Paper"></a>&nbsp;
  <a href="https://sailab.ai/cloning-atari-worlds/"><img src="docs/media/btn-page.png" height="42" alt="Project page"></a>&nbsp;
  <a href="https://github.com/sailab-ai/claws/releases/tag/v0.1.0"><img src="docs/media/btn-weights.png" height="42" alt="Weights"></a>
</p>

<p align="center">
  <strong>World models on Hugging Face</strong> ·
  <a href="https://huggingface.co/xiazaishuo/claws-upndown">Up'n Down</a> ·
  <a href="https://huggingface.co/xiazaishuo/claws-kungfumaster">Kung-Fu Master</a> ·
  <a href="https://huggingface.co/xiazaishuo/claws-hero">H.E.R.O.</a> ·
  <a href="https://huggingface.co/xiazaishuo/claws-qbert">Q*bert</a>
</p>

<h3 align="center">Whole Atari games, running inside neural networks.<br>Learned from data. Exact, frame after frame.</h3>

<p align="center"><img src="docs/media/stats.png" width="100%" alt="99.999% next-state accuracy over 119 million predictions. 16,151 error-free episodes. 30 minutes with zero state errors. 101% of real-game training, median over 25 games"></p>

World models used to come in two kinds: learned ones that drift, and exact ones that somebody wrote. **Claws is learned and
exact.** A Transformer watches a game's memory change, frame by frame, and learns to run it. No game code, no rules, only
transitions.

<p align="center"><img src="docs/media/compare.webp" width="100%" alt="Same actions, same game. In Boxing the original game and Claws stay identical, DIAMOND loses the state after 1.1 seconds and IRIS after 0.1 seconds"></p>

Other world models lose the game within seconds: 2.0 s for IRIS and 4.7 s for DIAMOND, median over 48 episodes of 12 games.
**Claws keeps 47 of the 48 to the end.**

<p align="center"><img src="docs/media/seaquest.webp" width="100%" alt="30 minutes, zero state errors. A full game of Seaquest: original, Claws and their difference, which stays empty"></p>

One uncut game of Seaquest. Claws gets the first state and the actions, and lives on its own predictions from there.
**107,951 of 108,000 rendered frames match the original pixel for pixel.**

<p align="center"><img src="docs/media/train.webp" width="100%" alt="Trained in Claws, tested in Atari. An Asterix agent learns inside the world model, and its score in the real game follows that of an agent trained in the real game"></p>

Ten million steps of PPO inside the network, then straight into the real game, with no fine-tuning. Across 25 games the median agent
scores **101%** of one trained in the real game.

## Break it. Bend it.

The models run live in your browser. Play them, then open them up.

<p align="center">
  <a href="https://sailab.ai/cloning-atari-worlds/play/#render"><img src="docs/media/try-render.png" width="32%" alt="Move objects: set a byte and the network redraws the screen"></a>
  <a href="https://sailab.ai/cloning-atari-worlds/play/#edits"><img src="docs/media/try-edits.png" width="32%" alt="Rewrite the rules of Pong by editing 44 neurons"></a>
  <a href="https://sailab.ai/cloning-atari-worlds/play/#damage"><img src="docs/media/try-damage.png" width="32%" alt="Disable neurons and watch the game break"></a>
</p>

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

## Why it doesn't drift

Every step commits the state back to discrete bytes. A correct step leaves nothing behind for the next one to inherit, so
step 10,000 is as clean as step 1. A mistake is no longer slow decay. It is one transition you can point at, collect
data for, and fix. Training needs only single steps, and a plain 8-layer Transformer.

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
