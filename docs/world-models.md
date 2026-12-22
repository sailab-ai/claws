# World models

## Small end-to-end run

Every stage on tiny settings, with one GPU and a few CPU cores, to see the whole loop turn before you launch a full study.

```bash
python -m claws.pipeline init --study runs/pong-smoke --game pong --smoke
WORKERS=6 GPUS=0 NPROC=1 bash scripts/run_study.sh runs/pong-smoke all
ARMS="selected d0" WORKERS=6 GPUS=0 NPROC=1 bash scripts/run_study.sh runs/pong-smoke final
```

The report is `runs/pong-smoke/RESULTS.md`; models are in `runs/pong-smoke/runs/`.

## Full study

```bash
python -m claws.pipeline init --study runs/pong --game pong
export GPUS=0,1,2,3 NPROC=4 WORKERS=32
bash scripts/run_study.sh runs/pong all
ARMS="selected d0" bash scripts/run_study.sh runs/pong final
```

Every stage can be interrupted and restarted. A study's protocol is locked when it is created; use a new folder to change
settings. Defaults are in [protocol.py](../claws/pipeline/protocol.py).

| Phase | What it does |
|---|---|
| `data` | plays full games with the planner and noisy variants, branches shorter rollouts from them, builds the initial dataset `d0`, a development set, a final set and a candidate pool |
| `teacher` | trains a model on `d0` |
| `acquire` | scores the pool with the teacher, selects key states, and executes every legal action from each in the emulator |
| `screen` | trains a model per selection rule for comparison |
| `final` | trains the final models named in `ARMS` |

`selected` picks states that are uncertain for the teacher or change rare bytes. `background` is a random control of the same
size, and `d0` has no added data. Development and final games are separate from training games and are never selected from.

Logging to Weights & Biases is off. To enable it, install the `wandb` extra and set `WANDB_MODE=online`.

## State and model interface

A full state is the 128 RAM bytes, the emulator bytes needed to resume the game exactly (`live`), and a game-over flag. The
model's part of it is set in `claws/ale/specs/<game>.json`:

- `target` and `target_live`: bytes the model predicts. Everything it predicts is fed back.
- `condition`: emulator bytes given to the model at every frame and never predicted. Empty for games that run on their own.
- `scope`: level cap. Leaving it ends the game for data collection.

These are the interfaces of the paper's models. The `data` phase stops if two transitions in a study have the same model
input and different targets.

`CLOSURE=1` searches the predicted bytes again on the study's own rollouts and overwrites the interface in the spec. That search
gives the model all `live` bytes, so its result is not an autonomous model.

`python -m claws.ale.audit` finds which emulator bytes a compact state needs, and `python -m claws.ale.repair` extends the list from
failing games.

## Data-collection planner

Exact simulation needs data from deep inside each game, so data is collected by a strong player: a planner that searches in the emulator
and scores survival and reward. Per-game skills live in [claws/mpc/games](../claws/mpc/games): objectives and controllers written against RAM,
and for Alien, Bank Heist and Q*bert, maps read from the installed ROM. They decide where the player goes. The world model sees
only the recorded transitions.

```bash
python -m claws.mpc.play --game pong --episodes 3 --frames 3600 --workers 3 --out runs/traces
```
