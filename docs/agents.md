# Agents

`claws.rl.ppo` trains PPO on one of two observations, in the learned game (`--env wm`) or in the emulator (`--env ale`).

- `--obs state`: the state bytes the world model predicts. Works for every included game whose world model you have.
- `--obs pixels`: four stacked 84 × 84 grayscale frames. In the learned game the frames come from a renderer. Supported
  for games whose world model runs on its own; trained renderer weights are included for Up'n Down.

An agent step is four frames. There are no sticky actions. A game starts with 1 + (0 to 29) + 4 no-op frames and lasts at
most 27,000 agent steps. Training uses the sign of the reward and treats a lost life as the end of an episode; evaluation
uses full games and unclipped rewards.

## Reproduce a released score

```bash
game=qbert
python scripts/fetch.py "$game"
for seed in 0 1 2; do
  python -m claws.rl.ppo --game "$game" --env wm --obs state --envs 512 --rollout 64 \
    --steps 10000000 --seed "$seed" --workers 30 --device cuda:0 --out "runs/$game/s$seed"
  python -m claws.rl.evaluate --agent "runs/$game/s$seed/agent.pt" --games 64 --workers 30 \
    --seed 12345 --no-wm --device cuda:0 --out "runs/$game/s$seed/eval.json"
done
```

Policies are sampled, so scores vary with the seed, device and batch size. Use a new output folder for every run. The
remaining defaults follow CleanRL's Atari PPO: 4 epochs, 8 minibatches, Adam at 2.5e-4 annealed to 0, discount 0.99, GAE 0.95,
clip 0.1, entropy 0.01, value 0.5, gradient norm 0.5.

## Quick check

```bash
python scripts/fetch.py upndown
python -m claws.rl.ppo --game upndown --env wm --obs state --device cpu \
  --envs 4 --rollout 4 --steps 32 --minibatches 2 --out runs/upndown-check
```

`return pending` in the log means that no game has finished yet.

## Pixels

```bash
python scripts/fetch.py --pixels
python -m claws.rl.ppo --game upndown --env wm --obs pixels --device cuda:0 \
  --envs 16 --rollout 8 --steps 256 --minibatches 4 --out runs/upndown-pixels
```

The Up'n Down renderer needs 12 state bytes that the world model does not predict. They are filled in from the lookup
tables in `assets/renderers/rules/upndown.npz`.

## Episode startup and hardware inputs

For games that run on their own, the emulator prepares the start of each game: the power-on frames and the first frames in
which an action can matter. After that the world model runs alone. For Alien, H.E.R.O., Krull, Kung-Fu Master and Q*bert an
emulator per environment receives the same actions throughout and supplies the hardware bytes; everything the agent sees is
the world model's prediction.

## Compare the learned game with the emulator

```bash
python -m claws.rl.lockstep --game upndown --agent assets/agents/upndown/s0.pt \
  --games 8 --max-steps 1000 --device cuda:0 --out runs/lockstep.json
```

Both worlds receive the same actions, chosen from the emulator's state. The output gives, per game, the first agent step at
which the state, the reward or the end of the game differs (`claws.rl.pixel_lockstep` also compares the rendered frames).
Without `--agent`, actions are random and held for 1 to 8 steps.

## Your own world model

Put a world model at `<folder>/<game>/last.pt` with its `config.json` and set `CLAWS_MODELS=<folder>`. A renderer goes to
`<folder>/<game>.pt` with `CLAWS_RENDERERS=<folder>`.
