# Robot dog hurdles

A simulated [Unitree Go2](https://www.unitree.com/go2) robot dog that learned to walk over hurdles, uneven blocks and stairs, using reinforcement learning. Trained in about 50 minutes on a 2-core CPU, with no GPU.

### ▶ [Drive it live in your browser](https://dnyanshwalwadkar.github.io/robot-dog-hurdles/play.html)

Nothing to install. Real physics, every trained brain, on a computer or a phone.

### ▶ [See inside its brain](https://dnyanshwalwadkar.github.io/robot-dog-hurdles/learn.html)

All 97 inputs lit up on the robot, the network, the rewards, and PPO explained. Or read the [illustrated guide](HOW_IT_WORKS.md).

[![The trained robot crossing hurdles, blocks and stairs](media/preview.gif)](media/training.mp4)

**[Watch the before-and-after video](media/training.mp4)** · **[Read the guide](GUIDE.md)**

Built with [MuJoCo](https://mujoco.org), [Gymnasium](https://gymnasium.farama.org) and [Stable-Baselines3](https://stable-baselines3.readthedocs.io).

## Results

Finished runs out of 100, on random courses the robot had never seen, with random shoves along the way:

| Course | 25% height | 50% | 75% | 100% |
|---|---|---|---|---|
| Hurdles (max 16 cm) | 100 | 99 | 100 | 93 |
| Uneven blocks (max 14 cm) | 100 | 100 | 97 | 97 |
| Stairs (max 13 cm steps) | 100 | 99 | 100 | 96 |
| All three in a row | 99 | 100 | 99 | 90 |

This is the brain after [Part 4](PUSHES.md), which traded a little of this for being much harder to push over. Before that, the original finished 95 to 99 in the last column. Its limit: at 20 cm hurdles, taller than any it practised on, it finished only 3 of 20 courses.

## Part 2: jumping

The same robot, with a second brain that jumps onto boxes and over walls the walking brain can't get past. Part 1 is unchanged.

[![The robot jumping onto boxes and over walls](media/jumping.gif)](media/jumping.mp4)

| Obstacle, up to | Walking brain | Jumping brain |
|---|---|---|
| Box 40 cm | 0% | 100% |
| Wall 40 cm | 0% | 96% |

**[Watch the jumping video](media/jumping.mp4)** · **[Results, conclusions and guide](JUMPING.md)**

```bash
python watch_jump.py --course boxes --height 0.4
```

## Part 3: thirteen new skills

Click any clip for the full-size video.

| | | | |
|---|---|---|---|
| [![1. Steering](media/clips/steer.gif)](media/clips/steer.mp4)<br>**1. Steering** | [![2. Jumping gaps](media/clips/gaps.gif)](media/clips/gaps.mp4)<br>**2. Jumping gaps** | [![3. Slopes](media/clips/slopes.gif)](media/clips/slopes.mp4)<br>**3. Slopes** | [![3. Ice](media/clips/ice.gif)](media/clips/ice.mp4)<br>**3. Ice** |
| [![4. Running](media/clips/run.gif)](media/clips/run.mp4)<br>**4. Running** | [![5. Getting up](media/clips/getup.gif)](media/clips/getup.mp4)<br>**5. Getting up** | [![6. One brain](media/clips/onebrain.gif)](media/clips/onebrain.mp4)<br>**6. One brain** | [![7. Standing tall](media/clips/stand.gif)](media/clips/stand.mp4)<br>**7. Standing tall** |
| [![7. Spinning](media/clips/spin.gif)](media/clips/spin.mp4)<br>**7. Spinning** | [![7. Dancing](media/clips/dance.gif)](media/clips/dance.mp4)<br>**7. Dancing** | [![8. Carrying a load](media/clips/carry.gif)](media/clips/carry.mp4)<br>**8. Carrying a load** | [![9. Crawling](media/clips/crawl.gif)](media/clips/crawl.mp4)<br>**9. Crawling** |
| [![10. Solving a maze](media/clips/findway.gif)](media/clips/findway.mp4)<br>**10. Solving a maze** | [![11. Walking by camera](media/clips/camera.gif)](media/clips/camera.mp4)<br>**11. Walking by camera** | [![12. Ready for reality](media/clips/real.gif)](media/clips/real.mp4)<br>**12. Ready for reality** | [![13. Backflip](media/clips/backflip.gif)](media/clips/backflip.mp4)<br>**13. Backflip** |

**[Results, graphs, what went wrong, and guide](SKILLS.md)** · **[All clips in one video](media/skills.mp4)** · **[Model weights](MODELS.md)**

## Part 4: hard to knock over

The first brains fell when pushed from the side. After extra practice, 11 of them can take much harder pushes.

[![The old and new brain taking the same pushes](media/pushes.gif)](media/pushes.mp4)

| Pushed at 2.0 m/s, from its worst side | Before | After |
|---|---|---|
| Running | 0% still up | 100% |
| Walking | 26% | 96% |
| Steering | 43% | 89% |

**[Watch the video](media/pushes.mp4)** · **[Every brain, what it cost, and guide](PUSHES.md)**

## Part 5: mapping a maze with SLAM

Without being told its position, the robot explores an unknown maze, draws a map of it, and remembers it. The second time, it walks straight to the target.

[![The robot next to the map it is drawing](media/slam.gif)](media/slam.mp4)

It mapped and solved all 150 test mazes, then solved all 150 again from memory in less than half the time on the bigger ones.

**[Watch the video](media/slam.mp4)** · **[How it works, results and guide](SLAM.md)**

## Drive it yourself

[![The robot dog lab, jumping on the Moon](media/lab.png)](https://dnyanshwalwadkar.github.io/robot-dog-hurdles/play.html)

**[Open the lab](https://dnyanshwalwadkar.github.io/robot-dog-hurdles/play.html)**

The lab runs every trained brain with real physics, live in your browser:

- **Drive** with the keyboard, build your own obstacle course, or watch it solve or map a new maze
- **22 activities**, most with adjustable difficulty, up to harder than anything it practised
- **Change the world:** Moon or Mars gravity, extra weight, weak motors, noisy sensors, slippery floors
- **Push it** from any side, as hard as you like
- **Run real tests:** compare brains, or test every difficulty and see where each one fails
- **See how it learned**, with the training graph for every skill

To run it on your own computer instead:

```bash
python -m http.server -d docs 8000      # then open http://localhost:8000/play.html
```

## How it learned

![Training progress for every skill](media/training/overview.png)

These are drawn from the real training logs in [`trained/logs/`](trained/logs), including rounds that failed. (Two early failures were overwritten; [SKILLS.md](SKILLS.md) says which.) Difficulty rises as the robot succeeds. A robot that masters 100% goes back to a random easier level, so the average settles around 80 to 90%.

## Inside its brain

[![The interactive explainer](media/how/page.png)](https://dnyanshwalwadkar.github.io/robot-dog-hurdles/learn.html)

**[Open the interactive explainer](https://dnyanshwalwadkar.github.io/robot-dog-hurdles/learn.html)** · **[Illustrated guide: inputs, reinforcement learning and PPO](HOW_IT_WORKS.md)**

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

**[Open the Part 1 simulator](https://dnyanshwalwadkar.github.io/robot-dog-hurdles/)**, or run it yourself:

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
| `train_push.py`, `push_test.py`, `watch_push.py`, `plot_push.py` | Part 4: practice against pushes, the test, the video and the graph |
| `slam.py`, `watch_slam.py`, `docs/slam.js` | Part 5: mapping, planning, the test and the video |
| `docs/play.html`, `docs/learn.html` | The browser lab, and the look inside the brain |
| `trained/` | Ready-made brains: untrained, one minute, fully trained, jumping, and the Part 3 skills |

## Limits

The simulated robot is given its exact speed and the exact ground height, and its legs don't collide with each other. A real robot has to estimate these from noisy sensors, so don't run this brain on real hardware as it is.

## Credits

The robot model is from MuJoCo Menagerie, © Unitree Robotics (BSD 3-Clause). See [THIRD_PARTY.md](THIRD_PARTY.md) for everything reused here.

## Licence

The code in this repository is under the [MIT Licence](LICENSE). The robot model and the bundled libraries keep their own licences, listed in [THIRD_PARTY.md](THIRD_PARTY.md).
