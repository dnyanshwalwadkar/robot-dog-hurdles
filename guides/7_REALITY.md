# Part 7: how real is it?

Everything here happens in a simulator. This part asks the uncomfortable questions: would it work with real sensors, in a different simulator, and is the learned brain any better than classic engineering?

[All guides](../README.md#guides)

1. [Only real senses](#1-only-real-senses)
2. [A second simulator](#2-a-second-simulator)
3. [Against a classic controller](#3-against-a-classic-controller)

## 1. Only real senses

The Part 1 brain is told its exact speed, its exact place in the lane and the exact ground height. No real robot knows those. So a new brain learned to walk with only this:

- a gyro and the direction of gravity
- its joint angles and speeds, and its own last order
- a heading from the gyro that slowly drifts
- a tiny depth camera, 24 × 16 pixels, 10 pictures a second

All of it noisy, and half the robots act 20 milliseconds late. Weight, grip and motor strength are different every time.

The old brain is the **teacher**. It can see everything. The **student** only gets the real senses, watches what the teacher would do, and has a memory, so it can work out its speed and the ground from what it has felt and seen.

| Course, share of full height | Student, real senses | Student, camera covered | Part 1 brain, given the same real senses |
|---|---|---|---|
| Hurdles, 50% | **95%** | 98% | 0% |
| Hurdles, 75% | **94%** | 52% | 0% |
| Hurdles, 100% | **60%** | 0% | 0% |
| Uneven blocks, 50% | **99%** | 94% | 0% |
| Uneven blocks, 75% | **94%** | 93% | 0% |
| Uneven blocks, 100% | **85%** | 62% | 0% |
| Stairs, 50% | **98%** | 71% | 0% |
| Stairs, 75% | **96%** | 0% | 0% |
| Stairs, 100% | **85%** | 0% | 0% |

200 runs per number.

- **The old brain is helpless without the simulator's help:** 0% on every course. That's how much it relied on being told its speed.
- **The student really uses its camera.** On stairs at 75% height it finishes 96%, and 0% with the camera covered.
- **It worked out its own speed** to within about 6 cm per second. Nobody tells it.
- **It isn't as good as its teacher.** At full height, hurdles drop from 99% to 60%.

## 2. A second simulator

A brain can learn to exploit small errors in one physics engine. So the same robot was rebuilt in [Drake](https://drake.mit.edu), which works out contacts in a completely different way, and the same brains ran there **without any retraining**. In free fall, the two copies agree to within a millimetre.

*Real motors* means less strength at high speed, 15% less strength overall and 10 milliseconds of delay.

| Course | Original: MuJoCo | Drake | Drake, real motors | Varied practice: MuJoCo | Drake | Drake, real motors |
|---|---|---|---|---|---|---|
| Walking, flat ground | 100% | 100% | 100% | 100% | 100% | 100% |
| Hurdles, 12 cm | 100% | 73% | 40% | 100% | 77% | 63% |
| Hurdles, 16 cm | 97% | 63% | 70% | 99% | 70% | 53% |
| Uneven blocks, 14 cm | 97% | 93% | 93% | 95% | 77% | 83% |
| Stairs, 10 cm | 100% | 70% | 57% | 100% | 70% | 70% |
| Stairs, 13 cm | 98% | 30% | 27% | 100% | 50% | 43% |
| Jumping on boxes, 30 cm | 100% | 0% | 0% | – | – | – |

30 runs per number in Drake, so differences below about 15 points can be luck.

**What it shows**

- **Walking transfers, precision doesn't.** Flat ground is perfect and blocks are close. On the highest stairs the original brain drops from 98% to 30%.
- **Practising with varied physics helps a little.** The second brain trained with random weight, grip, motor strength and delay. It does better on stairs (30% to 50%) and about the same elsewhere, a bit worse on blocks.
- **Jumping does not transfer at all.** 100% in MuJoCo, 0% in Drake. The jump depends on the exact way the feet push off. I also trained a jumper with varied physics, and it only finished about 57% of courses even in MuJoCo, so it isn't included.

If these brains went on a real robot tomorrow, I'd expect the Drake column, not the MuJoCo column.

## 3. Against a classic controller

Before learning took over, robot dogs walked with **model-predictive control** (MPC). It treats the robot as one heavy box pushed around by its feet. 50 times a second, it works out the best foot forces for the next third of a second. Nothing is learned.

I wrote one in [`mpc.py`](../robodog/control/mpc.py) (after [Di Carlo et al., 2018](https://doi.org/10.1109/IROS.2018.8594448)) and gave both the same tests on the same robot.

| | Classic (MPC) | Learned |
|---|---|---|
| Off by, when asked for 0.6 m/s | **0.008 m/s** | 0.057 m/s |
| Off by, when asked for 0.25 m/s sideways | **0.006 m/s** | 0.105 m/s |
| Off by, when asked to turn 1 rad/s | 0.047 rad/s | **0.018 rad/s** |
| Energy per metre and kilo | 0.69 | **0.44** |
| Fastest walk | 1.8 m/s | 1.8 m/s |
| Hardest sideways push it survives | 0.75 m/s | **3.75 m/s** |
| Heaviest surprise load | 13 kg | **15 kg** |
| Most slippery floor (grip, lower is icier) | 0.40 | **0.05** |
| Thinking time per decision | 8.61 ms | **0.07 ms** |

- **Classic is more exact.** It follows the ordered speed about seven times more closely forwards and more than ten times sideways, because that is precisely what it optimises.
- **Learned is tougher.** It survives a sideways push five times as hard, walks on ice, uses a third less energy, and decides over a hundred times faster.
- **This isn't the best MPC there is.** Mine keeps a fixed rhythm and a simple rule for where to step. A company's version would take harder pushes. It is a fair baseline, not the state of the art.

## Try it

```bash
pip install drake osqp
python -m robodog.realism.second_simulator --n 10
python -m robodog.realism.sensors_only test
python -m robodog.control.mpc compare
```
