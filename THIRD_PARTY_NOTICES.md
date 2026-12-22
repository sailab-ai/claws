# Third-party notices

Claws depends on the packages in `pyproject.toml`, which are installed separately under their own licenses. The parts below follow or
adapt other projects.

## Arcade Learning Environment (GPL-2.0)

`claws/rl/readouts.py` re-expresses the reward, lives and game-over logic of the per-game files in
[ALE](https://github.com/Farama-Foundation/Arcade-Learning-Environment) 0.10.1 as operations on predicted state bytes.
`claws/ale` reads ALE's snapshot format. ALE is copyright (c) 2009-2013 Yavar Naddaf, Joel Veness, Marc G. Bellemare and the
Reinforcement Learning and Artificial Intelligence Laboratory, and later contributors. It is based on Stella, copyright (c)
1995-2007 Bradford W. Mott and the Stella team, and its `lives()` methods are based on Xitari, from Google Inc. It is
distributed under the GNU General Public License, version 2 (see `LICENSE`).

## CleanRL (MIT)

The PPO settings and the pixel network in `claws/rl` follow [CleanRL](https://github.com/vwxyzjn/cleanrl)'s Atari PPO.

```
MIT License

Copyright (c) 2019 CleanRL developers

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## OCAtari (MIT)

The ice-floe geometry in the Frostbite planner follows [OCAtari](https://github.com/k4ntz/OC_Atari).

```
MIT License

Copyright (c) 2023 Quentin Delfosse, Jannis Blüml, Belal Alkufri, Bjarne Gregori, Christopher Schubert, Sebastian Gräfe, Timo Holst

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
