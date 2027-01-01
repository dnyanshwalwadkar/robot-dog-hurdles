# Robot dog

[![tests](https://github.com/dnyanshwalwadkar/robot-dog-hurdles/actions/workflows/tests.yml/badge.svg)](https://github.com/dnyanshwalwadkar/robot-dog-hurdles/actions/workflows/tests.yml) [![ros2](https://github.com/dnyanshwalwadkar/robot-dog-hurdles/actions/workflows/ros2.yml/badge.svg)](https://github.com/dnyanshwalwadkar/robot-dog-hurdles/actions/workflows/ros2.yml) [![docker](https://github.com/dnyanshwalwadkar/robot-dog-hurdles/actions/workflows/docker.yml/badge.svg)](https://github.com/dnyanshwalwadkar/robot-dog-hurdles/actions/workflows/docker.yml)

**Tell it what to find. It explores, draws a map, sees it, and goes there.**

[![The robot finds a red ball in a house it has never seen, comes back and dances](media/language/find.gif)](media/demo.mp4)

### ▶ [Watch the 60-second demo](media/demo.mp4) · [Read the report](docs/report/report.pdf) · [All results](guides/RESULTS.md)

A simulated [Unitree Go2](https://www.unitree.com/go2) robot dog that learned to walk, jump, take hard pushes, and find its way. Built with [MuJoCo](https://mujoco.org) and [PyTorch](https://pytorch.org), and trained on a 2-core CPU with no GPU.

### ▶ [Tell it what to find, live in your browser](https://dnyanshwalwadkar.github.io/robot-dog-hurdles/play.html#find) · [Watch its arm pick up a cube by sight](https://dnyanshwalwadkar.github.io/robot-dog-hurdles/play.html#pick) · [Open a door](https://dnyanshwalwadkar.github.io/robot-dog-hurdles/play.html#door) · [Drive it](https://dnyanshwalwadkar.github.io/robot-dog-hurdles/play.html) · [See inside its brain](https://dnyanshwalwadkar.github.io/robot-dog-hurdles/learn.html)

Nothing to install. Real physics and every trained brain, on a computer or a phone.

<a name="guides"></a>

## What it can do

| | Tested on new, random situations | Guide |
|---|---|---|
| **Walk** over hurdles, blocks and stairs | 90 to 97% finish at full height | [1. Walking](guides/1_WALKING.md) |
| **Jump** onto 40 cm boxes and over 40 cm walls | 100% and 96% | [2. Jumping](guides/2_JUMPING.md) |
| **13 more skills:** run, crawl, carry, backflip, walk by camera... | See the guide | [3. Skills](guides/3_SKILLS.md) |
| **Take a hard push** (2 m/s) from its worst side | 26% stayed up before, 96% now | [4. Pushes](guides/4_PUSHES.md) |
| **Map a maze** with SLAM and remember it | 150 of 150 mazes | [5. SLAM](guides/5_SLAM.md) |
| **Find a named object** in a new house, asked in plain English | 40 of 40 houses | [6. Finding things](guides/6_FINDING_THINGS.md) |
| **Walk with only real senses:** gyro, joints, tiny camera | 85 to 99% on most courses. The first brain: 0% | [7. How real is it?](guides/7_REALITY.md) |
| **Use an arm** to pick things up and open doors | 50 of 50, and 50 of 50 | [8. Arm](guides/8_ARM.md) |
| **Learn to pick up by sight** (ACT, from demonstrations) | 96 of 100 cubes. Whole job with a 6 cm map error: 40 of 40, the script 23 | [8. Arm](guides/8_ARM.md#learning-to-pick-things-up-by-sight) |
| **One brain for eleven skills** | 99 to 103% of the specialists' scores | [9. Movement](guides/9_MOVEMENT.md) |
| **Move like a real dog**, and a **humanoid** that walks and dances | Never fell in 8 s, and 86 to 96% for 20 s | [9. Movement](guides/9_MOVEMENT.md) |
| **Two robots** share one map. **Follow** a person | 9 of 12 houses, faster than one robot. Still with them after a minute: 10 of 16 | [10. People and teams](guides/10_PEOPLE_AND_TEAMS.md) |
| **Run on ROS 2** with Nav2, SLAM Toolbox and RViz | 11 of 12 new mazes mapped and solved | [ROS 2](guides/ROS2.md) |
| **The walking brain in C++**, as a ROS 2 node | Same answers as Python, about 0.1 ms a decision | [ROS 2](guides/ROS2.md#the-brain-in-c) |
<!-- more results -->

| [![Crossing hurdles, blocks and stairs](media/preview.gif)](media/training.mp4) | [![Picking up a cube and opening a door](media/arm/arm.gif)](media/arm/arm.mp4) |
|---|---|
| **It taught itself to walk** | **An arm** on its back |

| [![Nine skills from one network](media/motion/one_brain.gif)](media/motion/one_brain.mp4) | [![A humanoid walking and dancing](media/humanoid/humanoid.gif)](media/humanoid/humanoid.mp4) |
|---|---|
| **One network, every skill** | **A humanoid** learning the same way |

| [![Mapping a maze](media/slam.gif)](media/slam.mp4) | [![Old and new brain taking the same pushes](media/pushes.gif)](media/pushes.mp4) |
|---|---|
| **It draws its own map**, then uses it | **Before and after** push training |

[**See every skill as a clip**](guides/3_SKILLS.md#every-clip)

## Quick start

```bash
git clone https://github.com/dnyanshwalwadkar/robot-dog-hurdles && cd robot-dog-hurdles
make setup          # installs everything into .venv. Without make: pip install -r requirements.txt
make find           # the robot looks for a red ball
make watch          # live 3D window
```

`python -m robodog` lists every command. On macOS, start live windows with `mjpython` instead of `python`.

Or with Docker: `docker build -t robodog . && docker run robodog`. The whole repository is about 400 MB, because the videos and trained brains are included.

## Where things are

```
robodog/          the code
  core/             the robot's body, the courses and the learning problem
  walk/  jumping/   Parts 1 and 2: train, test, watch
  skills/           Part 3: thirteen more skills
  pushes/           Part 4: push training
  navigation/       maze solving and SLAM
  vision/           camera, object detector, 3D laser map, finding things
  language/         plain English to a list of steps
  arm/              picking up and opening doors
  imitation/        moving like a real dog
  humanoid/         a walking and dancing Unitree G1
  realism/          real senses only, and a second simulator
  control/          a classic controller without AI, to compare with
  tools/            graphs and exports for the browser
ros2/             the robot as a ROS 2 package, with Nav2 and SLAM Toolbox
guides/           how everything works, with results and what went wrong
trained/          ready-made brains, test results and training logs
docs/             the website: browser demo and explainer
media/            videos, clips and graphs
tests/            automatic checks, run on every push
Dockerfile        everything installed, ready to run
assets/           the robot model
```

More: [How the brain and the learning work](guides/HOW_IT_WORKS.md) · [All trained models](guides/MODELS.md)

## Limits

Everything here is simulation, and none of these brains has run on a real robot. In a [second simulator](guides/7_REALITY.md#2-a-second-simulator), walking still works, high stairs drop to 30 to 50%, and jumping fails completely. Most brains are given the robot's exact speed and ground height. [One of them](guides/7_REALITY.md#1-only-real-senses) does without.

What failed is written down too: the newer guides have a "what went wrong" part, and losing rows in [the results](guides/RESULTS.md) are marked ✗.

## Credits and licence

Code under the [MIT Licence](LICENSE). The robot model is from MuJoCo Menagerie, © Unitree Robotics (BSD 3-Clause). Everything reused here is listed in [THIRD_PARTY.md](guides/THIRD_PARTY.md). Built with help from Claude, an AI assistant.
