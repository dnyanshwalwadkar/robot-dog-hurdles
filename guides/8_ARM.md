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

## Learning to pick things up by sight

The arm above has to be *told* where the cube is. This one looks for itself. It learned from 626 demonstrations, and it only gets two small camera pictures (chest and hand) and the feeling in its own joints.

[![The network picks up cubes by sight. Its two camera pictures are on the right](../media/arm/learned.gif)](../media/arm/learned.mp4)

**Why it matters.** When the robot finds something with its own camera, the spot on its map is typically 6 cm off ([Part 6](6_FINDING_THINGS.md)). That is too far off for the scripted arm, and no problem for the learned one:

| The whole job: walk there, pick it up, put it in the box | Script | Learned |
|---|---|---|
| Told the place within 1 cm | 40 of 40 | 39 of 40 |
| Within 3 cm | 39 of 40, but only 10 at the first try | 40 of 40, 37 at the first try |
| **Within 6 cm** | **23 of 40, 4 at the first try** | **40 of 40, 28 at the first try** |

Both may try again within a minute. "Within 6 cm" means a random error with that standard deviation, in each direction.

| One try, standing in front of the cube | Lifted |
|---|---|
| New places, turns, lights, floors and cube colours | 96 of 100 |
| An orange cube, a colour it never saw | 94 of 100 |
| Half the light it was trained with | 93 of 100 |
| A brown floor it never saw | 90 of 100 |
| **The cube is moved while it reaches** | **44 of 100** |
| Cameras covered | 3 of 50 |

The last row shows that it really looks. The row above it is the weak spot: it often closes its hand where the cube used to be.

**How it learns.** The method is ACT, *Action Chunking with Transformers* ([Zhao et al., 2023](https://arxiv.org/abs/2304.13705)), in a small version written from scratch: [`act.py`](../robodog/arm/act.py).

1. **Watch.** The scripted arm shows how it is done, and it knows the exact place. Its arm is pushed off course on purpose and the cube is sometimes moved, so the lessons include putting mistakes right.
2. **Copy, two seconds at a time.** From one look, the network plans the next 20 arm positions at once. Planning in chunks keeps small mistakes from adding up.
3. **Blend.** It makes a new plan ten times a second and averages the ones that overlap. Without blending it lifted 24 of 30 instead of 27, which is too close to call.

| | |
|---|---|
| Input | Two 96 × 96 pictures, 7 joint positions, 2 tilt angles |
| Network | 2.2 million numbers: a small picture network per camera, then a transformer |
| Training | 7,000 steps of 48 examples, 41 minutes on two processor cores |
| Output | 5 joint angles and the gripper, for the next 2 seconds |

ACT also has a part that describes the *style* of each demonstration. Here it learned to ignore it, because the scripted teacher always does the job the same way.

## In your browser

**[Pick up a cube](https://dnyanshwalwadkar.github.io/robot-dog-hurdles/play.html#pick)** · **[Open a door](https://dnyanshwalwadkar.github.io/robot-dog-hurdles/play.html#door)**

The same physics and the same trained networks, on a computer or a phone. Under **Pick up**, switch between the arm that looks for itself and the one that is told the place, and choose how wrong the map is. The two small camera pictures are shown while it works. Click the grass to move the cube or the box, push the robot, or give it the old legs and watch what happens.

| Tested in Chrome and Node | |
|---|---|
| By sight, whole job, map within 6 cm | 50 of 50, 38 at the first try |
| Told the place, map within 6 cm | 33 of 50, 7 at the first try |
| Told the place within 1 cm | 100 of 100 |
| The door | 100 of 100 |

The network runs in plain JavaScript ([`docs/hand.js`](../docs/hand.js)) and gives the same plans as PyTorch to within 0.0005. Its pictures are drawn by the page, in the style of the simulator it learned in ([`docs/see.js`](../docs/see.js)).

## How it works

**The arm is classic robotics.** 50 times a second it works out which five joint angles put the fingers at the right spot (*inverse kinematics*). Because it does this again and again from the body's real position, the fingers stay steady while the body sways.

**The legs are learned.** The arm weighs about 2 kg, and stretched out in front it pulls the nose down. The steering brain from Part 3 had never felt that, and fell every time it reached for the floor. (It does manage the door, where the arm stays high.) So it practised for 6 million more decisions with a weight wandering about on its back. After that it stands level to within a degree or so while the arm works.

**The door is locked** until the handle is pressed down far enough, like a real one. The dog can't simply push it open.

## What went wrong on the way

- With the old legs brain, all 10 of the first tries ended in a fall or got nowhere.
- The arm sagged 1 cm under its own weight, so the fingers scraped the floor. Now it measures the sag and aims a little higher.
- The door scraped its own frame and jammed at 32 degrees. That was a mistake in the model, not in the robot.

## Limits

The scripted arm is *told* where the cube, the box and the handle are, to within about 1 cm. The learned arm finds the cube by sight once it stands near it, but the box and the door handle are still told. It isn't joined to the object search of [Part 6](6_FINDING_THINGS.md) yet. Its teacher is a script and not a person, it only knows one kind of cube, and its pictures leave out the robot's own legs. The arm is my own simple design, not a product you can buy.

## Try it

```bash
python -m robodog.arm.pick test
python -m robodog.arm.pick video out.mp4

python -m robodog.arm.learned_pick video out.mp4      # by sight
python -m robodog.arm.learned_pick test sight 100     # or: script 100, job 40
python -m robodog.arm.learned_pick record demos.npz 80 && python -m robodog.arm.learned_pick train my_act.pt demos.npz
python -m robodog.arm.train_legs my_laden.zip        # the extra practice for the legs, about 20 minutes
```
