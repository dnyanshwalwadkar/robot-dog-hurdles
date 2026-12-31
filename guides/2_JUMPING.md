# Part 2: teaching the robot dog to jump

Part 1 taught the robot to walk over obstacles up to 16 cm. This part asks: **if the obstacle is much taller, can it jump?**

Yes. It jumps onto boxes and over walls that stop the walking robot completely.

[![The robot jumping onto boxes and over walls](../media/jumping.gif)](../media/jumping.mp4)

**[Watch the full video](../media/jumping.mp4)** · [Back to Part 1](../README.md)

## Results

Each course has three obstacles in a row, at random positions, with random shoves. A run counts only if the robot gets past all three without falling.

| Obstacle, up to | Walking brain (Part 1) | Jumping brain (Part 2) |
|---|---|---|
| Box 10 cm | 100% | 99% |
| Box 20 cm | 85% | 96% |
| Box 30 cm | 0% | 98% |
| Box 40 cm | 0% | 100% |
| Box 50 cm | not tested | 91% |
| Wall 10 cm | 100% | 97% |
| Wall 20 cm | 6% | 100% |
| Wall 30 cm | 0% | 99% |
| Wall 40 cm | 0% | 96% |
| Wall 50 cm | not tested | 3% |

These are for the brain after [Part 4](4_PUSHES.md), whose extra practice also made it a better jumper. The original managed 95% on 40 cm boxes, 75% on 50 cm boxes and 85% on 40 cm walls. The conclusions below were written about the original.

The jumping brain had 400 runs per row and the walking brain 100. Boxes are 1.3 to 1.7 m long, to jump *onto*. Walls are 6 to 12 cm thick, to jump *over*. Obstacles in a run are 93 to 100% of the listed height.

**Is it really a jump?** Yes. The test measures how long nothing touches the ground. Whenever the robot cleared an obstacle, all four feet had been in the air together for at least 0.1 seconds. The average was 0.37 seconds on 40 cm boxes. On tall walls it sometimes pushes off the top with a back foot.

## Conclusions

1. **The body was already strong enough.** The robot and its motor limits are the same as in Part 1. Only the training changed.
2. **Rewards shape behaviour.** Part 1's rewards punish bouncing and ask for a steady trot, so that brain never jumps. Changing what earns points near an obstacle was enough.
3. **Starting from the walker worked.** The jumper began as a copy of the walking brain, and was getting onto 30 cm boxes within about 7 minutes of training.
4. **It can forget.** After a first round focused on tall obstacles, it finished only 15 of 60 runs over 20 cm walls. A second round with every height mixed in fixed that, but 50 cm boxes fell from 53 of 60 to 75%.
5. **Its limits are clear.** Boxes stop at about 50 cm and walls at about 40 cm, which are also the tallest it practised on. More training on taller obstacles might raise them. That's untested.
6. **One test isn't enough.** Sets of 100 runs over 40 cm walls gave anything from 82 to 92 finishes. That's why the table uses 400.

## How it works

Same robot, same 97 senses, same 12 motors and same network size as Part 1. [`jump.py`](../robodog/jumping/jump.py) changes the course and the rewards.

| Reward | Why |
|---|---|
| Run at 1.1 m/s, up from 0.7 | A jump needs a run-up |
| Points for each new best height near an obstacle, paid once | Encourages take-off. Paid once so that bouncing on the spot earns nothing |
| Points while all feet are off the ground near an obstacle | Prefers a jump to a scramble |
| Bonus for getting past each obstacle | The actual goal |
| Left and right legs move together near an obstacle | An even push |
| The trot rhythm and the bounce penalty switch off near an obstacle | They would forbid jumping |
| Bigger penalty for hitting shins | Clean clearance |

Training was about 25 million decisions in two rounds, roughly 55 minutes on a 2-core CPU.

## Try it

```bash
python -m robodog.jumping.watch_jump --course boxes --height 0.4        # live 3D window (on macOS: mjpython -m robodog.jumping.watch_jump ...)
python -m robodog.jumping.watch_jump --course walls --height 0.4
python -m robodog.jumping.evaluate_jump --heights 0.3,0.4,0.5           # repeat the test
python -m robodog.jumping.evaluate_jump trained/policy.zip --heights 0.3  # the Part 1 brain on the same course
```

Train your own, starting from the walking brain:

```bash
# round 1: gradually taller
python -m robodog.jumping.train_jump --steps 15e6 --out my_jumper
# round 2: every height mixed, more walls
python -m robodog.jumping.train_jump --start-from my_jumper/jump.zip --steps 10e6 --start-level -1 --replay-min 0 \
                     --explore 0.28 --lr 3e-4 --walls 3 --out my_jumper2
python -m robodog.jumping.evaluate_jump my_jumper2/jump.zip
```

Your numbers will differ a little. The included brain's first round also ran without the "natural pose" penalty near obstacles, which was added for round 2.

## Experiments

1. Remove the "be airborne" reward. Does it still jump, or climb?
2. Lower `RUN_SPEED` to 0.7. How much height does the run-up give?
3. Raise `MAX_BOX` to 0.65 and run another round. Where is the real limit?

## Limits

As in Part 1, the robot is given its exact speed and the exact ground height, and its legs don't collide with each other. The simulated motors also have a force limit but no speed or battery limit, which probably makes jumping easier than on the real robot. Don't run this brain on real hardware.
