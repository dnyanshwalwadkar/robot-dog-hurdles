# Part 5: mapping a maze with SLAM

SLAM stands for *simultaneous localisation and mapping*: drawing a map of an unknown place while working out where you are on it. The robot explores a maze it has never seen, maps all of it, and remembers the map. On its next visit it walks straight to the target.

[![The robot exploring a maze next to the map it is drawing](../media/slam.gif)](../media/slam.mp4)

**[Watch the video](../media/slam.mp4)** · **[Try it in your browser](https://dnyanshwalwadkar.github.io/robot-dog-hurdles/play.html#slam)** · [Part 1](../README.md) · [Part 2](2_JUMPING.md) · [Part 3](3_SKILLS.md) · [Part 4](4_PUSHES.md)

## Results

50 new mazes of each size, with random shoves along the way:

| Maze | Mapped it and reached the target | Average time | Again, from memory | Average time |
|---|---|---|---|---|
| 3 × 2 rooms | 50 of 50 | 12 s | 50 of 50 | 9 s |
| 5 × 4 rooms | 50 of 50 | 54 s | 50 of 50 | 21 s |
| 6 × 5 rooms | 50 of 50 | 83 s | 50 of 50 | 34 s |

| Maze | Counting steps alone ends | With SLAM, the worst moment in any run |
|---|---|---|
| 3 × 2 rooms | 22 cm off | 5 cm off |
| 5 × 4 rooms | 84 cm off | 13 cm off |
| 6 × 5 rooms | 155 cm off | 52 cm off, and it recovered |

In the browser version, the finished map covered at least 96% of the maze in every run we checked, up to 7 × 6 rooms.

## Is it cheating?

The skill 10 navigator is told its exact position. This one isn't. It gets only two things, both imperfect:

- **Odometry:** its own speed, added up 50 times a second. The speed is up to 6% off and the turning drifts, so the position gets worse and worse.
- **A laser scanner:** 240 distances all around, up to 4 m, five times a second, each off by about 1.5 cm.

It is also told where the target is, measured from where it first stood.

## How it works

Five times a second:

1. **Guess.** Add up the odometry since the last scan.
2. **Correct.** Nudge that guess until the laser hits land on walls already on the map. This is what keeps it from getting lost.
3. **Draw.** Every laser beam says "free" along its way and "wall" where it stops. The map is a grid of 5 cm squares, and each keeps a score. One bad reading can't ruin it, because later ones outvote it.
4. **Choose.** While exploring, it heads for the nearest *edge*: free floor next to somewhere it has never seen. When there are no edges left, the map is finished, and it goes to the target.
5. **Plan.** Find the cheapest route on its own map, keeping to the middle of corridors.
6. **Move.** Imagine one second of 105 different orders, drop the ones that bring its nose or tail near a wall, and give the best one to the steering brain.

On the next visit it loads the old map, and the first scan tells it where on that map it is standing.

**What is learned and what isn't:** the mapping and planning are classic robotics, with no neural network. The walking is still the trained steering brain. Many real robots are split up in a similar way.

## Try it

```bash
python -m robodog.navigation.slam test                 # the test above
python -m robodog.navigation.slam map map.png          # map one maze, and save the picture and the map (map.npz)
python -m robodog.navigation.watch_slam out.mp4        # the video
```

[`slam.py`](../robodog/navigation/slam.py) is the Python version, and `docs/slam.js` is the same method for the browser.

## What went wrong on the way

- **It explored half the maze and stopped.** A rounding error in the route planner made it think the rest was out of reach.
- **It tried to look through walls.** The nearest place to an unexplored spot was sometimes on the other side of a wall. Now it needs a clear line of sight.
- **It bumped into corners.** Aiming at the next point on the route ignored how its nose and tail swing. Step 6 fixed that.

## Limits

- The maze is flat and nothing in it moves.
- There is no *loop closure*, the step bigger systems use to straighten the whole map when they recognise a place they have been before. In much larger buildings the map would slowly bend. The browser's biggest maze shows a little of that: up to 32 cm off at the worst moment.
- To use an old map, it has to start close to where it started before, within about 40 cm.
- The walking brain itself still gets the robot's exact speed from the simulator, as in every other part.
