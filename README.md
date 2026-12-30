# Robot dog hurdles

A simulated [Unitree Go2](https://www.unitree.com/go2) robot dog that learned to walk over hurdles, uneven blocks and stairs, using reinforcement learning. Trained in about 50 minutes on a 2-core CPU, with no GPU.

[![The trained robot crossing hurdles, blocks and stairs](media/preview.gif)](media/training.mp4)

**[Watch the before-and-after video](media/training.mp4)** · **[Read the guide](GUIDE.md)**

Built with [MuJoCo](https://mujoco.org), [Gymnasium](https://gymnasium.farama.org) and [Stable-Baselines3](https://stable-baselines3.readthedocs.io).

## Results

Finished runs out of 100, on random courses the robot had never seen, with random shoves along the way:

| Course | 25% height | 50% | 75% | 100% |
|---|---|---|---|---|
| Hurdles (max 16 cm) | 100 | 100 | 100 | 95 |
| Uneven blocks (max 14 cm) | 100 | 98 | 99 | 99 |
| Stairs (max 13 cm steps) | 100 | 100 | 100 | 98 |
| All three in a row | 99 | 98 | 99 | 97 |

Its limit: at 20 cm hurdles, taller than any it practised on, it finished only 3 of 20 courses.

## Part 2: jumping

The same robot, with a second brain that jumps onto boxes and over walls the walking brain can't get past. Part 1 is unchanged.

[![The robot jumping onto boxes and over walls](media/jumping.gif)](media/jumping.mp4)

| Obstacle, up to | Walking brain | Jumping brain |
|---|---|---|
| Box 40 cm | 0% | 95% |
| Wall 40 cm | 0% | 85% |

**[Watch the jumping video](media/jumping.mp4)** · **[Results, conclusions and guide](JUMPING.md)**

```bash
python watch_jump.py --course boxes --height 0.4
```

## Part 3: thirteen new skills

Steering, 80 cm gaps, 28° ramps, ice, running, getting up, tricks, carrying, crawling, finding its own way, seeing with a camera, coping with messy conditions, and a backflip.

[![Clips of the new skills](media/skills.gif)](media/skills.mp4)

**[Watch the video](media/skills.mp4)** · **[Results, what went wrong, and guide](SKILLS.md)**

**Drive it yourself:** run `python -m http.server -d docs 8000`, then open <http://localhost:8000/play.html>.

## Quick start

```bash
git clone https://github.com/dnyanshwalwadkar/robot-dog-hurdles.git
cd robot-dog-hurdles
pip install -r requirements.txt

python watch.py --course mixed --level 0.7      # live 3D window (on macOS: mjpython watch.py ...)
python evaluate.py                              # repeat the test above
python train.py --steps 12e6 --out my_robot     # train your own from zero
```

`watch.py` also takes `--course flat|hurdles|blocks|stairs`, `--policy trained/one_minute.zip` to see an early brain, and `--video out.mp4` to save a video.

## Browser simulator

`docs/` holds a page that runs the real physics and the trained brain live in the browser. You can pick the obstacle, change its height, shove the robot, and compare brains.

```bash
python -m http.server -d docs 8000              # then open http://localhost:8000
```

![The browser simulator](media/simulator.png)

## What's inside

| File | What it does |
|---|---|
| `robot.py` | The body: loads the Go2 model, sets up motors and sensors |
| `courses.py` | The world: hurdles, blocks and stairs at any difficulty |
| `env.py` | The learning problem: what the robot senses, controls and earns points for |
| `train.py` | The learning: PPO, 256 robots at once |
| `evaluate.py` | Tests a brain on unseen courses |
| `watch.py` | Live viewer and video recorder |
| `export_web.py` | Exports a brain to the browser simulator |
| `jump.py`, `train_jump.py`, `evaluate_jump.py`, `watch_jump.py` | Part 2: the jumping course, training, test and viewer |
| `skills.py` and the files listed in [SKILLS.md](SKILLS.md) | Part 3: the thirteen new skills |
| `trained/` | Ready-made brains: untrained, one minute, fully trained, jumping, and the Part 3 skills |

## Limits

The simulated robot is given its exact speed and the exact ground height, and its legs don't collide with each other. A real robot has to estimate these from noisy sensors, so don't run this brain on real hardware as it is.

## Credits

The robot model is from MuJoCo Menagerie, © Unitree Robotics (BSD 3-Clause). See [THIRD_PARTY.md](THIRD_PARTY.md) for everything reused here.

## Licence

The code in this repository is under the [MIT Licence](LICENSE). The robot model and the bundled libraries keep their own licences, listed in [THIRD_PARTY.md](THIRD_PARTY.md).
