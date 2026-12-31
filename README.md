# Robot dog

A simulated [Unitree Go2](https://www.unitree.com/go2) robot dog that learned to walk, jump, take hard pushes, and map a maze it has never seen. Built with [MuJoCo](https://mujoco.org) and [PyTorch](https://pytorch.org), and trained on a 2-core CPU with no GPU.

[![The trained robot crossing hurdles, blocks and stairs](media/preview.gif)](media/training.mp4)

### ▶ [Drive it live in your browser](https://dnyanshwalwadkar.github.io/robot-dog-hurdles/play.html) · [See inside its brain](https://dnyanshwalwadkar.github.io/robot-dog-hurdles/learn.html)

Nothing to install. Real physics and every trained brain, on a computer or a phone.

## What it can do

| | Tested on new, random situations | Guide |
|---|---|---|
| **Walk** over hurdles, blocks and stairs | 90 to 97% finish at full height | [1. Walking](guides/1_WALKING.md) |
| **Jump** onto 40 cm boxes and over 40 cm walls | 100% and 96% | [2. Jumping](guides/2_JUMPING.md) |
| **13 more skills:** run, crawl, carry, backflip, walk by camera... | See the guide | [3. Skills](guides/3_SKILLS.md) |
| **Take a hard push** (2 m/s) from its worst side | 26% stayed up before, 96% now | [4. Pushes](guides/4_PUSHES.md) |
| **Map a maze** with SLAM and remember it | 150 of 150 mazes | [5. SLAM](guides/5_SLAM.md) |
<!-- more results -->

| [![Mapping a maze](media/slam.gif)](media/slam.mp4) | [![Old and new brain taking the same pushes](media/pushes.gif)](media/pushes.mp4) |
|---|---|
| **It draws its own map**, then uses it | **Before and after** push training |

[**See every skill as a clip**](guides/3_SKILLS.md#every-clip)

## Quick start

```bash
git clone https://github.com/dnyanshwalwadkar/robot-dog-hurdles && cd robot-dog-hurdles
pip install -r requirements.txt
python -m robodog                                          # list every command
python -m robodog.walk.watch --course mixed --level 0.7    # live 3D window (on macOS: mjpython -m ...)
python -m robodog.walk.evaluate                            # repeat a test
```

Or with Docker: `docker build -t robodog . && docker run robodog`

## Where things are

```
robodog/          the code
  core/             the robot's body, the courses and the learning problem
  walk/  jumping/   Parts 1 and 2: train, test, watch
  skills/           Part 3: thirteen more skills
  pushes/           Part 4: push training
  navigation/       maze solving and SLAM
  tools/            graphs and exports for the browser
guides/           how everything works, with results and what went wrong
trained/          ready-made brains, test results and training logs
docs/             the website: browser demo and explainer
media/            videos, clips and graphs
tests/            automatic checks, run on every push
assets/           the robot model
```

More: [How the brain and the learning work](guides/HOW_IT_WORKS.md) · [All trained models](guides/MODELS.md)

## Limits

Everything here is simulation, and none of these brains has run on a real robot. Most of them are given the robot's exact speed and the exact ground height, which a real robot has to estimate.

## Credits and licence

Code under the [MIT Licence](LICENSE). The robot model is from MuJoCo Menagerie, © Unitree Robotics (BSD 3-Clause). Everything reused here is listed in [THIRD_PARTY.md](guides/THIRD_PARTY.md). Built with help from Claude, an AI assistant.
