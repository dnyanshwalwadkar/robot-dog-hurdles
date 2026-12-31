# Part 3: thirteen new skills

Parts 1 and 2 taught the robot dog to walk over obstacles and to jump. Part 3 teaches it 13 more things, using the same robot and mostly the same method.

[![Clips of the new skills](../media/skills.gif)](../media/skills.mp4)

**[Watch the video](../media/skills.mp4)** · [Part 1](../README.md) · [Part 2](2_JUMPING.md)

**[Drive it live in your browser](https://dnyanshwalwadkar.github.io/robot-dog-hurdles/play.html).** Every skill below is in there, with a test bench and adjustable difficulty on most. To run it on your own computer, use `python -m http.server -d docs 8000` and open <http://localhost:8000/play.html>.

## Results

All tests use new random situations, usually 100 to 300 runs. "Before" is an older brain on the same test. "After" is the brain in this repository today, which has also had the push practice from [Part 4](4_PUSHES.md). The clips and training graphs show the brains as they were before that.

| # | Skill | Test | Before | After |
|---|---|---|---|---|
| 1 | Steering | Follow 7 different orders | can't be steered | within about 0.1 m/s of the order, no falls |
| 2 | Gaps | Four 80 cm gaps in a row | 0% | **100%** |
| | | Four 90 cm gaps, wider than it practised | 0% | 99% |
| | | Four 20 cm gaps | 6% | 98% |
| 3 | Slopes | 28° ramps, up and down | 0% | **98%** |
| | Ice | Grip 0.12, like wet ice | 1% | **100%** |
| 4 | Running | Top speed on flat ground | 0.7 m/s | **6.4 m/s**, see the note below |
| 5 | Getting up | Dropped at random, up to upside down | not tested | **100%**, typically within half a second |
| 6 | One brain | Hurdles, box, stairs and wall mixed, 75% height | 82% | **96%** |
| | | The same at full height | 46% | 80% |
| 7 | Stand on back legs | Stay up for 8 seconds | - | 97% |
| | Spin | Turning on the spot | - | 0.65 turns a second, no falls |
| | Dance | Sway and bob to a beat | - | within 1.5° and 3 cm of the moves, no falls |
| 8 | Carrying | 7 kg over low hurdles | 98% | 97%, see the note below |
| 9 | Crawling | Under 24 cm bars, without touching them | 0% | **100%** |
| 10 | Solving a maze | Mazes of 5 × 4 rooms it had never seen | 7% | **100%** |
| | | Mazes of 6 × 5 rooms | not tested | 98% |
| | | Through 16 obstacles inside a fence | not tested | 90% |
| 11 | Camera | 13 cm stairs, using only a depth camera | 0% with the camera covered | **95%** |
| | | 16 cm hurdles | 0% with the camera covered | 53% |
| 12 | Ready for reality | Falls in 10 s with noisy senses, late commands and weak motors | 37% fall | **2% fall** |
| 13 | Backflip | Land facing forward, full Earth gravity | - | **100%** |

The full numbers are in [`trained/skills/results.json`](../trained/skills/results.json).

## Every clip

Click any clip for the full-size video.

| | | | |
|---|---|---|---|
| [![1. Steering](../media/clips/steer.gif)](../media/clips/steer.mp4)<br>**1. Steering** | [![2. Jumping gaps](../media/clips/gaps.gif)](../media/clips/gaps.mp4)<br>**2. Jumping gaps** | [![3. Slopes](../media/clips/slopes.gif)](../media/clips/slopes.mp4)<br>**3. Slopes** | [![3. Ice](../media/clips/ice.gif)](../media/clips/ice.mp4)<br>**3. Ice** |
| [![4. Running](../media/clips/run.gif)](../media/clips/run.mp4)<br>**4. Running** | [![5. Getting up](../media/clips/getup.gif)](../media/clips/getup.mp4)<br>**5. Getting up** | [![6. One brain](../media/clips/onebrain.gif)](../media/clips/onebrain.mp4)<br>**6. One brain** | [![7. Standing tall](../media/clips/stand.gif)](../media/clips/stand.mp4)<br>**7. Standing tall** |
| [![7. Spinning](../media/clips/spin.gif)](../media/clips/spin.mp4)<br>**7. Spinning** | [![7. Dancing](../media/clips/dance.gif)](../media/clips/dance.mp4)<br>**7. Dancing** | [![8. Carrying a load](../media/clips/carry.gif)](../media/clips/carry.mp4)<br>**8. Carrying a load** | [![9. Crawling](../media/clips/crawl.gif)](../media/clips/crawl.mp4)<br>**9. Crawling** |
| [![10. Solving a maze](../media/clips/findway.gif)](../media/clips/findway.mp4)<br>**10. Solving a maze** | [![11. Walking by camera](../media/clips/camera.gif)](../media/clips/camera.mp4)<br>**11. Walking by camera** | [![12. Ready for reality](../media/clips/real.gif)](../media/clips/real.mp4)<br>**12. Ready for reality** | [![13. Backflip](../media/clips/backflip.gif)](../media/clips/backflip.mp4)<br>**13. Backflip** |

## Each skill, with its clip and training graph

### 1. Steering

[![1. Steering](../media/clips/steer.gif)](../media/clips/steer.mp4)

Follows orders to walk, back up, sidestep and turn.

![Training graph](../media/training/steer.png)

### 2. Jumping gaps

[![2. Jumping gaps](../media/clips/gaps.gif)](../media/clips/gaps.mp4)

Four 80 cm gaps in a row: 100% of runs.

![Training graph](../media/training/gaps.png)

### 3. Slopes / ice

[![3. Slopes](../media/clips/slopes.gif)](../media/clips/slopes.mp4) [![3. Ice](../media/clips/ice.gif)](../media/clips/ice.mp4)

28° ramps, up and down: 98%. Very low grip, like wet ice: 100%. Slopes and ice share one brain.

![Training graph](../media/training/slopes.png)

### 4. Running

[![4. Running](../media/clips/run.gif)](../media/clips/run.mp4)

6.4 m/s on flat ground, probably faster than the real robot could manage. Round 2 added a stricter limit on joint speed.

![Training graph](../media/training/run.png)

### 5. Getting up

[![5. Getting up](../media/clips/getup.gif)](../media/clips/getup.mp4)

Stands up from any position: 100%. The very first attempt, where the robot learned to lie still, is not in this graph: its log was overwritten by the redesigned round.

![Training graph](../media/training/getup.png)

### 6. One brain

[![6. One brain](../media/clips/onebrain.gif)](../media/clips/onebrain.mp4)

Works out by itself when to step and when to jump: 96% on a mixed course at 75% height. Round 2 made it worse overall, so the included brain is from round 1.

![Training graph](../media/training/onebrain.png)

### 7. Standing tall / spinning / dancing

[![7. Standing tall](../media/clips/stand.gif)](../media/clips/stand.mp4) [![7. Spinning](../media/clips/spin.gif)](../media/clips/spin.mp4) [![7. Dancing](../media/clips/dance.gif)](../media/clips/dance.mp4)

Stays on its back legs for 8 seconds in 97% of runs. 0.65 turns a second, no falls. Sways and bobs to a beat. All three tricks share one brain.

![Training graph](../media/training/tricks.png)

### 8. Carrying a load

[![8. Carrying a load](../media/clips/carry.gif)](../media/clips/carry.mp4)

7 kg over low hurdles: 97%. In round 1 the hurdle course was too long for its time limit, which is why so few runs finished. An earlier round, spoiled by a physics bug, was overwritten and is not shown.

![Training graph](../media/training/carry.png)

### 9. Crawling

[![9. Crawling](../media/clips/crawl.gif)](../media/clips/crawl.mp4)

Under 24 cm bars without touching them: 100%.

![Training graph](../media/training/crawl.png)

### 10. Solving a maze

[![10. Solving a maze](../media/clips/findway.gif)](../media/clips/findway.mp4)

Solved 200 of 200 new mazes of 5 × 4 rooms, in about 14 seconds each. This is the navigator brain, which gives orders to the steering brain. In the clip it walks into a dead end, turns round and finds the right way.

**The first version cheated.** Its obstacles had open grass on both sides, and it only earned points for getting closer to the target. So it learned to walk around them: in 78% of its successful runs, it spent more than a quarter of the trip outside every obstacle. Three things changed:

- **A real maze.** Closed all the way round, with one way in and exactly one route to the target.
- **Fair points.** It now earns points for the walking distance left through the maze, not the straight line. That distance is used only during training, and the robot never sees it.
- **A memory.** It remembers how often it has been in each direction. Without that, it can't tell a dead end it has already tried from a new corridor. It isn't given a map.

![Training graph](../media/training/findway.png)

### 11. Walking by camera

[![11. Walking by camera](../media/clips/camera.gif)](../media/clips/camera.mp4)

Full-height stairs using only a depth camera: 95%. It learns by copying the Part 1 walker, so it counts lessons.

![Training graph](../media/training/camera.png)

### 12. Ready for reality

[![12. Ready for reality](../media/clips/real.gif)](../media/clips/real.mp4)

Noisy senses, late commands, weak motors: falls drop from 37% to 2%.

![Training graph](../media/training/real.png)

### 13. Backflip

[![13. Backflip](../media/clips/backflip.gif)](../media/clips/backflip.mp4)

Lands facing forward in full Earth gravity: 100%. Shown at half speed. The first two rounds landed, but twisted to face backwards. Round 3 started again with a rule against tipping sideways, and learned nothing for 7 million decisions before it clicked.

![Training graph](../media/training/backflip.png)

### Parts 1 and 2, for comparison

![Training graph for walking](../media/training/walk.png)

![Training graph for jumping](../media/training/jump.png)

## What didn't go to plan

- **Carrying needed no special training.** The Part 1 walking brain already carries up to 7 kg almost perfectly. The trained version is no better at that, only slower, though it is now much harder to push over.
- **Running is probably too fast to be real.** The joints stay under the speed a real motor can reach, but the simulated motors keep full strength at any speed. Real ones don't.
- **One brain is a compromise.** It handles the mixed course far better than either specialist. On a single obstacle type, the specialist usually wins: 93% against 80% on hurdles, and 96% against 72% on 40 cm walls. A second training round made it worse overall, so this is the first one.
- **The camera struggles with the tallest hurdles.** Its picture is only 16 by 12 dots, 10 times a second.
- **Narrow gaps are harder than wide ones.** It practised mostly wide gaps, so 20 cm ones tripped it more often: 82%. After the push practice it is 98%.
- **Getting up failed at first.** The robot learned to lie still. Starting it slightly tilted, and working up to upside down, fixed it.
- **The backflip took three versions.** The first two landed every time, but twisted to face backwards. Ending every try that tipped sideways gave a clean flip.
- **The navigator found a shortcut.** It walked around the obstacles instead of through them. See [skill 10](#10-solving-a-maze).
- **Bugs we caught by checking:** a "gap" that was accidentally filled in, two courses too long for their time limit, and a load that the physics flung hundreds of metres. All were fixed, and the affected skills were retested.

## How each one was taught

| Skill | The main idea |
|---|---|
| Steering | Random orders during practice, with points for matching speed and turning |
| Gaps | Starts from the jumping brain. Gaps widen as it succeeds, and a missed landing ends the run |
| Slopes and ice | Ramps get steeper, and grip gets lower |
| Running | Points for speed, and penalties for joints spinning too fast |
| Getting up | Points for each bit it turns upright, then for standing still |
| One brain | Every obstacle type mixed. It must work out from the ground ahead whether to step or jump |
| Tricks | One brain with a switch for each trick |
| Carrying | A loose box in a tray, with a weight the robot isn't told |
| Crawling | Extra senses for the next bar's distance and height. Touching a bar ends the run |
| Solving a maze | A second, small brain looks in 24 directions, remembers where it has been, and gives orders to the steering brain. It learned on a simple dot in about half an hour, then worked on the full robot without more training |
| Camera | The walking brain acts as teacher. The student sees only the depth picture and its own joints, and has a memory |
| Ready for reality | Every practice robot gets different noise, delays, weight, grip and motor strength |
| Backflip | Practice starts at about half of Earth's gravity, and rises to full |

## Try them

```bash
python -m robodog.skills.watch_skill backflip            # live 3D window (on macOS: mjpython -m robodog.skills.watch_skill ...)
python -m robodog.skills.evaluate_skill gaps             # repeat a test, or: all
python -m robodog.skills.train_skill steer               # train one yourself, 15 to 45 minutes each
python -m robodog.navigation.find_way train                  # the navigator
python -m robodog.skills.camera train                    # the camera student
```

[`watch_skill.py`](../robodog/skills/watch_skill.py) knows: `steer`, `gaps`, `slopes`, `ice`, `run`, `getup`, `onebrain`, `stand`, `spin`, `dance`, `carry`, `crawl`, `findway`, `camera`, `real` and `backflip`.

Some included brains had extra rounds with different settings (running, tricks, carrying, getting up and the backflip), so one run of [`train_skill.py`](../robodog/skills/train_skill.py) may not match the table. To add a round:

```bash
python -m robodog.skills.train_skill getup --start-from my_skills/getup.zip --explore 0.4 --start-level 0.7 --out my_skills2
```

## The files

| File | What's inside |
|---|---|
| [`skills.py`](../robodog/skills/skills.py) | The shared base, and skills 1 to 5 |
| [`skills_more.py`](../robodog/skills/skills_more.py) | Skills 6 to 9, 12 and 13 |
| [`find_way.py`](../robodog/navigation/find_way.py), [`camera.py`](../robodog/skills/camera.py) | Skills 10 and 11 |
| [`train_skill.py`](../robodog/skills/train_skill.py), [`evaluate_skill.py`](../robodog/skills/evaluate_skill.py), [`skill_tests_more.py`](../robodog/skills/skill_tests_more.py), [`watch_skill.py`](../robodog/skills/watch_skill.py) | Training, testing and watching |
| [`export_skills.py`](../robodog/tools/export_skills.py), `docs/play.html`, `docs/lab-sim.js`, `docs/brains/` | The browser lab |
| [`plot_training.py`](../robodog/tools/plot_training.py), `trained/logs/` | The training graphs and the logs they come from |
| `trained/skills/` | The trained brains, listed in [MODELS.md](MODELS.md) |

## Limits

This is all simulation. Even the "ready for reality" brain has never been near a real robot, and it still receives a speed estimate that a real robot would have to work out for itself. Apart from the camera skill, the robot is told the exact ground height. Its legs don't collide with each other, which makes getting up and the backflip easier than they really are.
