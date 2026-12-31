# Part 4: hard to knock over

The first brains fell over when they were pushed from the side. In practice they had only felt gentle shoves, up to 0.5 m/s in each direction, while the demo's push button used 1.2 m/s. So we gave 11 of the trained brains extra practice against much harder pushes.

[![The old and new steering brain taking the same pushes](../media/pushes.gif)](../media/pushes.mp4)

**[Watch the video](../media/pushes.mp4)** · [Part 1](../README.md) · [Part 2](2_JUMPING.md) · [Part 3](3_SKILLS.md) · **[Push it yourself](https://dnyanshwalwadkar.github.io/robot-dog-hurdles/play.html)**

## Results

Each robot gets one sudden push from the left, right, front or back. It passes if it hasn't fallen 3 seconds later. The table shows the **worst** of the four directions, before and after, with 100 robots per direction.

| Brain | 1.0 m/s | 1.5 m/s | 2.0 m/s |
|---|---|---|---|
| Running | 98% → **100%** | 41% → **100%** | 0% → **100%** |
| One brain | 100% → **100%** | 100% → **100%** | 71% → **99%** |
| Jumping | 100% → **100%** | 68% → **100%** | 51% → **98%** |
| Walking | 96% → **100%** | 79% → **99%** | 26% → **96%** |
| Spinning and dancing | 62% → **100%** | 39% → **100%** | 25% → **95%** |
| Steering | 77% → **98%** | 61% → **96%** | 43% → **89%** |
| Ice | 100% → **100%** | 69% → **100%** | 7% → **80%** |
| Ready for reality | 84% → **100%** | 67% → **91%** | 45% → **80%** |
| Carrying a load | 87% → **100%** | 36% → **100%** | 17% → **78%** |
| Crawling | 100% → **100%** | 91% → **98%** | 36% → **76%** |
| Jumping gaps | 73% → **96%** | 36% → **75%** | 7% → **18%** |

A push of 1.0 m/s means the whole 15 kg body suddenly moves 1 metre per second faster in that direction. Most brains were pushed on flat ground. Ice, crawling and gaps were pushed on their own courses at 60% difficulty.

![Before and after, for every brain](../media/training/push.png)

The full numbers are in [`trained/push_before.json`](../trained/push_before.json) and [`trained/push_after.json`](../trained/push_after.json).

## What it cost

Every brain also took its original test again.

| | Before | After |
|---|---|---|
| **Better** | | |
| Jumping over 40 cm walls | 85% | 96% |
| Jumping onto 50 cm boxes | 75% | 91% |
| One brain, mixed course at full height | 72% | 80% |
| Standing on back legs for 8 seconds | 76% | 97% |
| Four 20 cm gaps | 82% | 98% |
| **Worse** | | |
| Walking, all three obstacles at full height | 97% | 90% |
| Walking, stairs at full height | 98% | 96% |
| Carrying over blocks, 1 to 7 kg | 99 to 100% | 93 to 97% |
| Steering, sidestep when asked for 0.30 m/s | 0.27 m/s | 0.19 m/s |
| Running, top speed | 6.6 m/s | 6.4 m/s |

The rest stayed within a few points.

## How it was done

1. **Start from the trained brain**, not from zero, so it keeps what it knows.
2. **Push hard and often.** About every 2 seconds, two thirds of the time from the side. Sometimes a second push follows before the robot has recovered.
3. **Let each robot set its own level.** Staying up makes its next pushes stronger, up to 2.6 m/s. Falling makes them weaker.
4. **Protect the old skill.** Some robots only get gentle pushes, and everyone keeps practising the normal courses.
5. **Make falling cost more.** Three times as much as before.

**What went wrong:** after the first round the walker was very hard to push over, but finished only 63 of 100 runs over the tallest hurdles, down from 95. It had traded skill for safety. Walking, steering, jumping and carrying got a second, calmer round, with half the robots getting gentle pushes only. That brought the walker back to 93.

## Try it

```bash
python -m robodog.pushes.push_test steer walk                      # how hard a push can it take?
python -m robodog.pushes.push_test steer --dir trained/before_push # the same test for the old brain
python -m robodog.pushes.watch_push out.mp4 --brain steer          # old and new, side by side
python -m robodog.pushes.train_push steer --start-from trained/before_push/skills/steer.zip --steps 9e6 --out my_push   # train it yourself, about 20 minutes
```

The second round, for the four brains that needed it:

```bash
python -m robodog.pushes.train_push walk  --start-from my_push/walk.zip  --out my_push2 --gentle .5 --easiest .6 --explore .2 --lr 2e-4 --start-push 1.6 --kinds flat,hurdles,hurdles,hurdles,hurdles,hurdles,blocks,stairs
python -m robodog.pushes.train_push steer --start-from my_push/steer.zip --out my_push2 --gentle .5 --explore .15 --lr 2e-4 --start-push 1.8
python -m robodog.pushes.train_push jump  --start-from my_push/jump.zip  --out my_push2 --gentle .5 --easiest .15 --explore .2 --lr 2e-4 --start-push 1.4 --kinds flat,boxes,boxes,walls,walls,walls
python -m robodog.pushes.train_push carry --steps 4e6 --start-from my_push/carry.zip --out my_push2 --gentle .5 --easiest .4 --explore .2 --lr 2e-4 --start-push 1.6 --kinds hurdles,hurdles,hurdles,blocks,flat
```

First-round lengths were 9 million decisions for steering, 7 for `real` and `tricks`, 6 for walking, jumping and `onebrain`, 5 for running, gaps, slopes and crawling, and 4 for carrying (`--steps`). Gaps, slopes and crawling had one round, with `--gentle .5 --easiest .3 --explore .25`. The log is [`trained/logs/push.csv`](../trained/logs/push.csv).

## Limits

- **No robot survives every push.** Past about 2 m/s, falls become more common. Gaps are the weakest: a push in mid-jump leaves nothing to stand on.
- **Not retrained:** getting up, the backflip, the navigator and the camera brain. Standing on the back legs was not push-tested.
- The original brains are kept in [`trained/before_push/`](../trained/before_push). The Part 1 to 3 videos and training graphs show those originals.
