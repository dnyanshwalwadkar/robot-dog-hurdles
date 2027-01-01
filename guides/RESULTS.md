# All results in one place

Every number comes from a test in this repository, on situations the robot had not seen in training. This page is written by `python -m robodog.tools.results` from the files in [`trained/`](../trained), so it can't drift away from the tests.

Unless it says otherwise, the baseline is the brain the skill grew from, or a simpler method. Rows where the new method does **not** win are kept in, and marked ✗.

## Moving

| Test | This robot | Baseline | Baseline is |
|---|---|---|---|
| Hurdles, 16 cm | 93% finish | – | – |
| Uneven blocks, 14 cm | 97% finish | – | – |
| Stairs, 13 cm | 96% finish | – | – |
| Jump onto 40 cm boxes | 100% | 0% | the walking brain |
| Leap 80 cm gaps | 100% | 0% | the jumping brain |
| 28 degree ramp | 98% | 0% | the walking brain |
| Ice, grip 0.12 | 100% | 1% | the walking brain |
| Crawl under 24 cm | 100% | 0% | the walking brain |
| Run | 6.41 m/s | 0.7 m/s | the walking brain |
| Walk through a hard push, 2 m/s, worst side | 96% | 26% | before push training |
| ✗ Carry 5 kg over blocks | 95% | 100% | the walking brain, which turned out not to need carrying practice |
| ✗ One brain on 16 cm hurdles | 80% | 97% | the walking brain, a specialist |

## Moving like a real dog

| Movement | Stays up | Legs off by | Speed (real dog) | Turning (real dog) | Stays up when only played back |
|---|---|---|---|---|---|
| Pace | 100% | 5.2° | 0.93 (0.93) m/s | -0.09 (0.0) rad/s | 0% |
| Trot | 100% | 4.1° | 1.5 (1.5) m/s | -0.11 (0.0) rad/s | 0% |
| Spin | 100% | 6.1° | 0.13 (0.17) m/s | 1.57 (2.34) rad/s | 75% |
| Backwards | 100% | 7.2° | 1.35 (1.5) m/s | 0.22 (0.0) rad/s | 0% |

## One brain for eleven skills

| Skill | Points, compared with its specialist | Finishes: one brain | Finishes: specialist | Falls: one brain | Falls: specialist |
|---|---|---|---|---|---|
| Walk over obstacles | 99% | 95% | 99% | 4% | 1% |
| Steer | 99% | – | – | 0% | 0% |
| Leap across gaps | 100% | 99% | 99% | 1% | 1% |
| Slopes and ice | 101% | 100% | 99% | 0% | 1% |
| Run | 100% | – | – | 0% | 0% |
| Get up after a fall | 100% | 100% | 100% | 0% | 0% |
| Walk and jump, mixed course | 100% | 79% | 81% | 21% | 19% |
| Stand, spin, dance | 100% | – | – | 0% | 0% |
| Carry a load | 100% | 100% | 100% | 0% | 0% |
| Crawl | 100% | 66% | 69% | 0% | 0% |
| Backflip | 103% | 100% | 100% | 0% | 0% |

## The humanoid

| Movement | Stays up for 20 s | With gentle shoves (0.2 m/s) | ✗ With harder shoves (0.4 m/s) | Joints off by | The same plan, only played back |
|---|---|---|---|---|---|
| Walk | 86% | 78% | 46% | 11.1° | 0% |
| Sidestep | 96% | 56% | 14% | 9.1° | 0% |
| Groove | 90% | 72% | 14% | 10.0° | 0% |

## Finding, following, fetching

| Test | This robot | Baseline | Baseline is |
|---|---|---|---|
| Find a named object in a new house | 40 of 40, typically 23 s | – | – |
| Understand a sentence | 32 of 40 | 23 of 40 | keyword rules |
| Carry out a whole spoken-style order | 12 of 12 | – | – |
| Walk by its own 3D laser map: hurdles, 16 cm | 100% | 0% | assuming flat ground |
| Walk by its own 3D laser map: uneven blocks, 14 cm | 93% | 32% | assuming flat ground |
| Walk by its own 3D laser map: stairs, 13 cm | 100% | 0% | assuming flat ground |
| ✗ Find its way by camera alone (average error) | 18 cm | 3 cm | the laser |
| Two robots map a house | 30 s | 37 s | one robot |
| Follow a person for a minute | still with them in 10 of 16 | – | – |
| ✗ Predict where people will walk: bumps in 12 minutes | 8 | 0 | only looking at where they are now. Prediction is switched off |
| Pick up a cube and drop it in a box | 50 of 50 | – | – |
| Open a door with a handle and walk through | 50 of 50 | – | – |
| Pick up a cube by sight, learned from demonstrations | 96 of 100 | 3 of 50 | the same network with its cameras covered |
| Walk, pick up and put in the box, told the place within 6 cm | 40 of 40 | 23 of 40 | the scripted arm |
| Pick up a cube that is moved while the arm reaches | 44 of 100 | – | – |

## A classic controller against the learned brain

The better one is in bold.

|  | Classic, no learning (MPC) | Learned |
|---|---|---|
| Follows 0.6 m/s forward, error | **0.008** | 0.057 |
| Energy per metre and kilo at 0.6 m/s | 0.685 | **0.438** |
| Follows sideways 0.25 m/s, error | **0.006** | 0.105 |
| Follows a turn of 1 rad/s, error | 0.047 | **0.018** |
| Fastest walk, m/s | 1.8 | 1.8 |
| Hardest push from the side, m/s | 0.75 | **3.75** |
| Heaviest surprise load, kg | 13.0 | **15.0** |
| Lowest grip | 0.4 | **0.05** |
| Thinking time per decision, ms | 8.606 | **0.073** |

## Only real senses

No exact speed, position or ground height: a gyro, joints and a small depth camera, all noisy.

| Course, share of full height | Student | Part 1 brain with the same senses |
|---|---|---|
| Hurdles, 50% | 95% | 0% |
| Hurdles, 75% | 94% | 0% |
| Hurdles, 100% | 60% | 0% |
| Blocks, 50% | 99% | 0% |
| Blocks, 75% | 94% | 0% |
| Blocks, 100% | 85% | 0% |
| Stairs, 50% | 98% | 0% |
| Stairs, 75% | 96% | 0% |
| Stairs, 100% | 85% | 0% |

## A second simulator

See [the reality guide](7_REALITY.md) for the table and what it means.

## Was it luck?

The walking brain, trained from nothing 3 times per recipe, for 3 million decisions (the published one had 18 million).

![Training curves of every run](../media/graphs/study.png)

| Recipe | Courses finished at 40% height, every run | At 70% height, every run |
|---|---|---|
| Full recipe | 99%, 99%, 98% | 88%, 90%, 86% |
| No difficulty ladder | 72%, 100%, 100% | 51%, 98%, 99% |

**The ladder doesn't make the robot better. It makes training dependable.** Without it, two of three runs did better than any run with it, and one spent half its time falling over and never caught up. With it, all three ended within a few points of each other. Six runs are too few to say how often each happens. But one run of each could have "proved" either side.
