# Part 8: an arm on its back

The dog picks a cube up from the floor and drops it in a box. It also opens a door: it presses the handle down, pushes, and walks through.

[![Picking up a cube, then opening a door](../media/arm/arm.gif)](../media/arm/arm.mp4)

**[Watch the video](../media/arm/arm.mp4)** · [All guides](../README.md#guides)

## Results

50 tries of each, with new positions every time:

| | |
|---|---|
| Cube in the box | 50 of 50, every one with the first grip |
| Door opened, and walked through | 50 of 50 |
| Falls | 0 |

## In your browser

**[Pick up a cube](https://dnyanshwalwadkar.github.io/robot-dog-hurdles/play.html#pick)** · **[Open a door](https://dnyanshwalwadkar.github.io/robot-dog-hurdles/play.html#door)**

The same physics, the same legs brain and the same arm maths, on a computer or a phone. Click the grass to move the cube or the box, push the robot while it works, or give it the old legs and watch what happens. In 100 runs of each it dropped every cube in the box and got through every door (`node tests/browser_arm.mjs 100`).

## How it works

**The arm is classic robotics.** 50 times a second it works out which five joint angles put the fingers at the right spot (*inverse kinematics*). Because it does this again and again from the body's real position, the fingers stay steady while the body sways.

**The legs are learned.** The arm weighs about 2 kg, and stretched out in front it pulls the nose down. The steering brain from Part 3 had never felt that, and fell every time it reached for the floor. (It does manage the door, where the arm stays high.) So it practised for 6 million more decisions with a weight wandering about on its back. After that it stands level to within a degree or so while the arm works.

**The door is locked** until the handle is pressed down far enough, like a real one. The dog can't simply push it open.

## What went wrong on the way

- With the old legs brain, all 10 of the first tries ended in a fall or got nowhere.
- The arm sagged 1 cm under its own weight, so the fingers scraped the floor. Now it measures the sag and aims a little higher.
- The door scraped its own frame and jammed at 32 degrees. That was a mistake in the model, not in the robot.

## Limits

It is *told* where the cube, the box and the handle are, to within about 1 cm. Finding things with the camera is [Part 6](6_FINDING_THINGS.md), and the two are not joined up yet. The arm is my own simple design, not a product you can buy.

## Try it

```bash
python -m robodog.arm.pick test
python -m robodog.arm.pick video out.mp4
python -m robodog.arm.train_legs my_laden.zip        # the extra practice for the legs, about 20 minutes
```
