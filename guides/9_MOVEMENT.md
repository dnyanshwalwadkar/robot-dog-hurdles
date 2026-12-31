# Part 9: new ways of learning to move

Three experiments: copying a real dog, putting every skill in one brain, and teaching a humanoid.

[All guides](../README.md#guides)

1. [Moving like a real dog](#1-moving-like-a-real-dog)
2. [One brain for every skill](#2-one-brain-for-every-skill)
3. [A humanoid that walks and dances](#3-a-humanoid-that-walks-and-dances)

## 1. Moving like a real dog

[![The robot next to the real dog's recorded movement](../media/motion/dog.gif)](../media/motion/dog.mp4)

A real dog was filmed with markers on its body. That recording, scaled to the robot, is the one behind. The one in front is the robot in full physics, trying to make the same movement.

| Movement | Stays up for 8 s | Legs off by | Speed: robot / dog | Turning: robot / dog |
|---|---|---|---|---|
| Pace | 100% | 5.2° | 0.93 / 0.93 m/s | |
| Trot | 100% | 4.1° | 1.50 / 1.50 m/s | |
| Spin | 100% | 6.1° | | 1.6 / 2.3 rad/s |
| Trot backwards | 100% | 7.2° | 1.35 / 1.49 m/s | |

**Why not just play the recording?** Because it falls over: nobody stayed up for 8 seconds in the pace or the trot. A recording knows nothing about balance. So the robot is paid for matching the dog's legs, feet, body and speed at every moment, and has to find out for itself how to do that without falling. This is the method of [Peng et al., 2020](https://xbpeng.github.io/projects/Robotic_Imitation/), and the recordings come from their project.

**What it didn't manage:** the spin is a third slower than the dog's. "Trot backwards" is the forward recording played in reverse, not a real dog walking backwards.

```bash
python -m robodog.imitation.dog_motion test
python -m robodog.imitation.dog_motion train my_dog.zip        # about 25 minutes
```

## 2. One brain for every skill

[![Nine skills at the same time, all from one network](../media/motion/one_brain.gif)](../media/motion/one_brain.mp4)

All nine robots above run the **same network**. A switch tells it which skill to do.

| Skill | Points, compared with its specialist | Finishes: one brain | Finishes: specialist |
|---|---|---|---|
| Walk over obstacles | 99% | 95% | 99% |
| Steer | 99% | no finish line | |
| Leap across gaps | 100% | 99% | 99% |
| Slopes and ice | 101% | 100% | 99% |
| Run | 100% | no finish line | |
| Get up after a fall | 100% | 100% | 100% |
| Walk and jump, mixed course | 100% | 79% | 81% |
| Stand, spin, dance | 100% | no finish line | |
| Carry a load | 100% | 100% | 100% |
| Crawl | 100% | 66% | 69% |
| Backflip | 103% | 100% | 100% |

It scores 99 to 103% of what the specialists score, with 178,000 numbers instead of their 675,000 together. 100 runs per skill at full difficulty, so a few percent either way is luck.

**How it learned.** The eleven specialists are the teachers. The pupil moves the robot itself, gets into its own kinds of trouble, and at every moment is told what the specialist would do there. This is *policy distillation* with [DAgger](https://arxiv.org/abs/1011.0686). It took 15 minutes, because copying a teacher is far easier than discovering a backflip by trial and error.

**The first version was worse:** 55% on the mixed walk-and-jump course, where the specialist gets 81%. Three times more practice robots on the hard courses, and a longer training, closed the gap.

```bash
python -m robodog.skills.all_in_one test
python -m robodog.skills.all_in_one train my_all_in_one.pt
```

## 3. A humanoid that walks and dances

[![A Unitree G1 walking and dancing](../media/humanoid/humanoid.gif)](../media/humanoid/humanoid.mp4)

The same recipe on a very different body: a Unitree G1 humanoid with 29 motors. One network does all three movements.

| Movement | Stays up for 20 s | With gentle shoves, 0.2 m/s | With harder shoves, 0.4 m/s | The same plan, only played back |
|---|---|---|---|---|
| Walk | 86% | 78% | 46% | 0% |
| Side-step dance | 96% | 56% | 14% | 0% |
| Groove | 90% | 72% | 14% | 0% |

50 runs per number, with a random shove about every 3 seconds.

**How it learned.** I designed the walk and the dances on paper: where the feet, hips and hands should be at each moment ([`moves.py`](../robodog/humanoid/moves.py)). Playing that plan on the motors ends on the floor within a second or two. The network sees the plan and its own balance, and adds small corrections 50 times a second. It practised for 29 million decisions, about an hour and a half.

**What went wrong on the way.** After the first 20 million decisions I let it practise more with big learning steps. It forgot how to stand: 93% dropped to 13%. Starting again from the good version with six times smaller steps fixed that.

**What it can't do.** It walks at 0.54 m/s, not the planned 0.7. It holds one arm out for balance, which nobody asked for. A shove of 0.4 m/s still knocks it over more often than not. The robot dog takes 2 m/s, but it has two more legs.

```bash
python -m robodog.humanoid.watch out.mp4        # downloads the robot's body panels the first time, 38 MB
python -m robodog.humanoid.learn test
python -m robodog.humanoid.learn train my_humanoid.zip
```
