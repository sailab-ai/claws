# Renderers

A renderer maps state bytes to the 210 × 160 screen, as a class per pixel over the game's palette. It is trained separately
from the world model on pairs from the emulator: natural frames, and counterfactual frames whose visible bytes were resampled.

Settings are included for Asterix, Freeway, H.E.R.O., Pong, Q*bert and Seaquest in
[claws/render/specs](../claws/render/specs). The release includes trained weights for Up'n Down.

```bash
python -m claws.mpc.play --game pong --episodes 3 --frames 3600 --workers 3 --out runs/traces
python -m claws.render.data --game pong --traces 'runs/traces/pong_*.npz' --test 2 \
  --counterfactual 600 --test-counterfactual 200 --chunk 100 --workers 6 --out runs/render-data
python -m claws.render.train --data runs/render-data --out runs/render --steps 120 --eval-every 60 \
  --eval-size 256 --batch 16 --stream 4 --hard-frac 0.3 --p -1 --warmup 10
python -m claws.render.evaluate --ckpt runs/render/last.pt --out runs/render/eval.json
```

This is a short run on one GPU. The held-out trace needs at least 2,000 frames and the training traces 6,000 together. For the
paper's models we used batch 256, up to 240,000 steps, learning rates from 3e-4 to 6e-4, and either full or U(0, 1)
resampling (`--p 1` or `--p -1`) with a 30% share of hard samples.

`--arch xconv` (default) is the convolutional model with byte tokens. `--arch dit` is a patch Transformer. The paper used
it for Freeway.
