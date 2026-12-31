# Guide: how the robot dog learned to walk

For anyone new to robotics or reinforcement learning. Basic Python is enough.

- [The idea](#the-idea)
- [1. The body](#1-the-body)
- [2. The world](#2-the-world)
- [3. What it senses and controls](#3-what-it-senses-and-controls)
- [4. What earns points](#4-what-earns-points)
- [5. The learning](#5-the-learning)
- [6. Testing it honestly](#6-testing-it-honestly)
- [Train your own](#train-your-own)
- [Experiments](#experiments)
- [If something goes wrong](#if-something-goes-wrong)

## The idea

Nobody writes the steps of the walk. The robot tries things, gets a score, and shifts toward whatever scored better. This loop runs 50 times a second:

```
sense (97 numbers) -> neural network -> 12 joint angles -> physics moves -> score
        ^                                                     |
        +-----------------------------------------------------+
```

## 1. The body

[`robot.py`](../robodog/core/robot.py) loads a Unitree Go2, a real robot dog of about 15 kg, from MuJoCo Menagerie. Each leg has three motors: hip, thigh and knee.

Each motor acts like a spring pulling the joint toward a target angle. `KP` is how stiff the spring is and `KD` how much it damps. The motors have the force limits given in the robot model, so the dog can't do impossible things.

To make training fast, the detailed body shapes are replaced by simple ones and the legs don't collide with each other.

## 2. The world

[`courses.py`](../robodog/core/courses.py) builds random courses from boxes. Every course has a difficulty from 0 to 1:

| Obstacle | Height at difficulty 1 |
|---|---|
| Hurdles | 16 cm |
| Uneven blocks | 14 cm |
| Stairs | 13 cm per step, four up and down again |

**Curriculum.** Each robot starts on tiny obstacles. Finishing a course makes its next one harder. Getting less than halfway makes it easier. Without this, the robot would face tall hurdles before it could stand.

## 3. What it senses and controls

`make_obs` in [`env.py`](../robodog/core/env.py) builds the 97 numbers the network sees:

| Numbers | Meaning |
|---|---|
| 9 | Body velocity, rotation rate, which way is up |
| 2 | Heading and position across the lane |
| 24 | Angle and speed of the 12 joints |
| 12 | Its own last action |
| 2 | A rhythm clock, two steps per second |
| 48 | Ground height at points around and ahead of it |

The output is 12 numbers: how far to move each joint's target from the standing pose.

## 4. What earns points

`_reward` in [`env.py`](../robodog/core/env.py) is where you say what you want. It's the most important function in the project.

| Kind | Examples |
|---|---|
| Large rewards | Walking at 0.7 m/s, making progress, staying in the lane |
| Small rewards | Moving diagonal legs together to the clock, lifting feet clear of the ground ahead |
| Penalties | Falling, bouncing, wobbling, jerky actions, wasted energy, sliding feet, hitting shins |

The rhythm reward is the one hint about *how* to walk. The rest says only what a good result looks like.

## 5. The learning

[`train.py`](../robodog/walk/train.py) uses PPO (Proximal Policy Optimization) from Stable-Baselines3:

1. 256 robots each act for 24 steps, with some randomness so that they explore.
2. PPO works out which actions scored better than expected.
3. It nudges the network toward them, in small steps so that it doesn't forget what already works.
4. Repeat.

The network is small: 97 inputs, layers of 256 and 128 neurons, 12 outputs, or about 60,000 connection strengths.

The included brain was trained in two stages: about 12 million decisions from zero, then 6 million more focused on tall obstacles. The second stage raised full-height hurdles from 75 to 95 finishes in 100.

Random shoves during training teach it to recover its balance.

## 6. Testing it honestly

[`evaluate.py`](../robodog/walk/evaluate.py) runs 100 new random courses per setting, using a different random seed from training, and counts finishes and falls. Look at that rather than the training score: a robot can earn a high score in ways you didn't intend.

### Results

Finished runs out of 100, on random courses the robot had never seen, with random shoves along the way:

| Course | 25% height | 50% | 75% | 100% |
|---|---|---|---|---|
| Hurdles (max 16 cm) | 100 | 99 | 100 | 93 |
| Uneven blocks (max 14 cm) | 100 | 100 | 97 | 97 |
| Stairs (max 13 cm steps) | 100 | 99 | 100 | 96 |
| All three in a row | 99 | 100 | 99 | 90 |

This is the brain after [Part 4](4_PUSHES.md), which traded a little of this for being much harder to push over. Before that, the original finished 95 to 99 in the last column. Its limit: at 20 cm hurdles, taller than any it practised on, it finished only 3 of 20 courses.

## Train your own

```bash
python -m robodog.walk.train --steps 12e6 --out my_robot
python -m robodog.walk.evaluate my_robot/policy.zip
python -m robodog.walk.watch --policy my_robot/policy.zip --course hurdles --level 0.8
```

Then, to push it further on tall obstacles:

```bash
python -m robodog.walk.train --resume my_robot/policy.zip --steps 6e6 --lr 2.5e-4 \
                --start-level 0.85 --replay-min 0.6 --out my_robot2
```

How to read a progress line:

```
2.21M   301s rew  35.05 len  517 std 0.48 | flat L0.80 100%  hurdles L0.52  91% ...
```

| Part | Meaning |
|---|---|
| `2.21M`, `301s` | Decisions practised, and seconds so far |
| `rew` | Average score per attempt. It should rise |
| `len` | Average attempt length in steps of 0.02 s |
| `std` | How much it's experimenting. It should fall slowly |
| `hurdles L0.52 91%` | Average hurdle difficulty, and how far along the course robots get |

To put your brain in the browser simulator:

```bash
python -m robodog.tools.export_web docs brain-trained=my_robot/policy.zip
```

## Experiments

1. Set `SPEED` to 1.0 in [`env.py`](../robodog/core/env.py) and retrain. Does it trot faster or fall more?
2. Set the "lift feet" reward to 0. Can it still clear hurdles?
3. Change `PHASE` to `[0, .5, 0, .5]`. Legs on the same side now move together, a gait called a pace.
4. Add your own obstacle to [`courses.py`](../robodog/core/courses.py), such as a gap between two platforms.

Change one thing at a time, and compare with [`evaluate.py`](../robodog/walk/evaluate.py).

## If something goes wrong

| Problem | Try |
|---|---|
| macOS: the live window won't open | Run `mjpython -m robodog.walk.watch` instead of `python -m robodog.walk.watch` |
| Linux server with no screen | `MUJOCO_GL=egl python -m robodog.walk.watch --video out.mp4` |
| Training runs out of memory | `--envs 128` |
| Saving a video is slow | Normal without a GPU. Use the live window or the browser simulator |
| The browser simulator stays on "Loading" | Open it through `python -m http.server -d docs 8000`, not by double-clicking the file |
