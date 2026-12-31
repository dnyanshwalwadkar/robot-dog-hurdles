# Part 10: people, teams, and finding its way by camera

[All guides](../README.md#guides)

1. [Following a person](#1-following-a-person)
2. [Two robots, one map](#2-two-robots-one-map)
3. [Finding its way by camera alone](#3-finding-its-way-by-camera-alone)

## 1. Following a person

[![Following the person in red while others walk about](../media/vision/follow.gif)](../media/vision/follow.mp4)

The robot follows the person in red. Two others, in blue and green, walk about and get in the way.

| 16 new houses, one minute each | |
|---|---|
| Still with the person at the end | 10 of 16 |
| Share of the time within 2.2 m | 56% |
| Bumps into anybody | 2 in 16 minutes |
| Falls | 0 |

**This is the weakest skill in the project.** People turn round, walk through doorways and disappear, and the robot needs several seconds to find them again.

**How it works.** The camera finds a person in the right colour. The laser notices everybody who moves: something is standing where the map says the floor is free. It keeps clear of where they are. If someone comes within arm's length it steps aside, still facing the person it follows. If it loses them, it goes to where it last saw them, looks the way they went, then all round, then searches the house.

**An idea that failed.** From two looks the robot can tell how fast someone walks, so I let it plan around where people *will be* a second later. That sounds smarter, and it made things worse: 8 bumps in 12 minutes, against 0 when it only looks at where they are now. Here people stop when the robot is in their way, so the prediction was often wrong, and the robot steered into the space where they had stopped. It is switched off.

## 2. Two robots, one map

[![Two robots map a house and find out how their maps fit](../media/vision/team.gif)](../media/vision/team.mp4)

Each robot starts in a different room, facing a random way, and draws its own map. Nobody tells them where the other one is. When both have seen the same two objects, say the blue ball and the purple cone, that shows how one map fits on the other. From then on they share what they see and split up what is left.

| 12 new houses | One robot | Two robots |
|---|---|---|
| Mapped the whole house | 12 | 9 |
| Time, in houses where both managed it | 37 s | 30 s |

- They worked out how their maps fit in 11 of 12 houses, to within 7 cm, typically.
- **Two robots are faster but less reliable.** Once they bumped into each other in a doorway and one fell. Twice they stopped with a room missing. They need better manners in doorways, and that is not solved here.

## 3. Finding its way by camera alone

Could it manage without a laser? This version uses only a depth camera: no laser, no step counting, no gyro.

![The map from the camera next to the map from the laser](../media/vision/visual_slam.png)

| 12 houses, about 15 m of walking each | Average error | Worst house |
|---|---|---|
| Laser | 3 cm | 6 cm |
| **Camera** | 18 cm | 36 cm |
| Camera, without recognising old places | 23 cm | 49 cm |
| Counting steps | 28 cm | 52 cm |

1. Find up to 900 distinctive corners in the picture, and pair them with those of the last key picture.
2. The depth picture makes every corner a 3D point. The movement that lines up both clouds is how the camera moved.
3. When a place looks like one seen earlier, tie the two together and spread the error over the whole loop.
4. Draw the map from the corrected places. The nose bobs while walking, so every picture first finds the floor in itself.

**The laser is five times more accurate, so the robot keeps it.** The camera is good enough to know which room it is in, not to thread a doorway. It also needs something to look at: in this test, the walls are covered in colourful pictures. On bare white walls it lost its way completely.

## Try it

```bash
python -m robodog.vision.follow follow 5
python -m robodog.vision.film follow out.mp4
python -m robodog.navigation.team video out.mp4
pip install opencv-python-headless
python -m robodog.vision.visual_slam map out.png
```
