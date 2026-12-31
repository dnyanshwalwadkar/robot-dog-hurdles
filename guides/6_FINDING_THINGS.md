# Part 6: tell it what to find

> "Find the red ball, then come back and dance."

The robot turns that sentence into steps, explores a house it has never seen, draws a map, spots the ball with its own camera, walks up to it, finds its way home and dances.

[![Finding the red ball, coming back and dancing](../media/language/find.gif)](../media/language/find.mp4)

**[Try it in your browser](https://dnyanshwalwadkar.github.io/robot-dog-hurdles/play.html#find)** · **[Watch the video](../media/language/find.mp4)** · [All guides](../README.md#guides)

## Results

| Test | Result |
|---|---|
| **Find a named object**, 40 new houses | Found in 40 of 40, typically in 23 seconds. No falls |
| Where it puts objects on its map | 6 cm off, typically |
| Things on its maps that weren't there | 12 of 166 |
| **Recognise objects**, 800 new pictures | 84% average precision. The colour is right 94% of the time |
| **Understand a sentence**, 40 sentences it wasn't tuned on | Language model 32 of 40, simple keyword rules 23 of 40 |
| **Carry out a whole order**, such as "spin, then look for the red cone and return" | 12 of 12, in new houses |
| **Walk by its own 3D laser map** | As well as when it is told the ground height: see [below](#3d-laser-mapping) |

The first version found 34 of 40. I changed three things after looking at the failures, then tested on 40 *different* houses. That is where 40 of 40 comes from.

## Who does what

```mermaid
flowchart LR
  you["You: find the red ball"] --> plan["Language model<br/>makes a list of steps"]
  plan --> skills["Explore, go to, come back, dance"]
  camera["Camera"] --> eyes["Detector network<br/>what and where"] --> map["Map with objects"]
  laser["Laser"] --> slam["SLAM"] --> map
  map --> skills --> legs["Trained steering brain<br/>12 motors"]
```

| Part | Learned or classic? |
|---|---|
| Understanding the sentence | A language model somebody else trained (Qwen2.5) |
| Seeing objects | Learned, trained from nothing in this repository |
| Map, position, route | Classic robotics |
| Walking and tricks | Learned, trained in this repository |

## How each part works

### Understanding the sentence

A small language model runs on your own computer. It can only answer in steps the robot really has: while it writes, every other word is made impossible. So it can choose the wrong step, but it can't invent a skill. Asked for something it can't do, it should answer *refuse*.

The model only plans. It never controls the legs.

### Seeing

The detector is a small network of 441,000 numbers, trained here on 9,000 pictures from the robot's own camera with random rooms, light and colours. The simulator knows what is in every picture, so no labelling by hand was needed. It draws boxes around balls, boxes, cones, chairs, plants and people. The colour comes from the pixels in the box, and the distance from the depth camera.

### Remembering

Each sighting is placed on the map and merged with earlier ones nearby. After four looks, the robot believes it. After one to three looks it thinks "is that the ball?" and walks closer to check.

### Searching

It goes to the edge of the map first. When the map is complete, it goes to floor the camera hasn't looked at yet. If nothing turns up, it takes one more round and looks from closer by.

## In the browser

[The live version](https://dnyanshwalwadkar.github.io/robot-dog-hurdles/play.html#find) runs entirely on your own computer or phone, with nothing to install. It has the same physics, the same walking brain, the same way of mapping, and **the same trained detector**, which looks at real pictures from the robot's head camera five times a second.

| 40 new houses, a random thing each time | |
|---|---|
| Really stood in front of the right thing | 39 |
| Mistook something else for it | 1 |
| Found its way back | 40 |

Two things differ from the Python version. The browser understands orders by keywords, because the language model is a 2 GB download. And it measures distances with the laser instead of a depth camera.

The code: [`house.js`](../docs/house.js) for the house, the orders and the search, and [`eyes.js`](../docs/eyes.js) for the detector.

## 3D laser mapping

The Part 1 brain needs the ground height around its feet, and the simulator used to hand it over. Now a spinning laser measures it, and the robot walks by its own map of 4 cm squares.

![The height map the robot built, from above and from the side](../media/vision/heightmap.png)

| Course, full height | Told the answer | Its own laser map | Assuming flat ground |
|---|---|---|---|
| Hurdles, 16 cm | 92% | 100% | 0% |
| Uneven blocks, 14 cm | 95% | 93% | 32% |
| Stairs, 13 cm | 97% | 100% | 0% |

60 runs each, so differences of a few percent are luck. The map drifts forward by up to 30 cm over a 12 m course. That doesn't matter, because the robot and its map drift together.

## What went wrong on the way

- **The camera was tilted up when the distance maths thought it was tilted down.** Objects landed underground and were thrown away.
- **Yellow chairs were called orange** because of their wooden legs. Now it reads the colour from the seat and back.
- **"Come back" took 0.2 seconds.** It was still holding the route to the ball, and thought it had arrived.
- **Standing on its back legs ended in a fall** in both orders that asked for it, because it had no way to come down again. Now its "get up from anything" brain lands it.
- **A smaller language model (1.5 billion numbers) was worse than keyword rules:** 24 against 28 of 40, on the first set of sentences. The one used now has 3 billion.

## Limits

- The house, the objects and the light are simulated and simpler than a real home.
- The language model still gets 1 in 5 sentences wrong, mostly by adding a step or mixing up left and right.
- It knows six kinds of object in six colours, and nothing else.

## Try it

```bash
pip install llama-cpp-python huggingface_hub        # for the language model. Without it, keyword rules are used
python -m robodog.language.obey "find the red ball, then come back and dance"
python -m robodog.vision.find_object "blue chair"
python -m robodog.vision.find_object test           # the 40 searches
python -m robodog.vision.detector test
python -m robodog.vision.lidar3d test
```

The first language command downloads the model, about 2 GB. Its licence (Qwen Research Licence) allows research and personal use, not commercial use.
