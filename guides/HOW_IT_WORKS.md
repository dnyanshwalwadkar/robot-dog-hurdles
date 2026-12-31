# How it works: inside the robot dog's brain

What goes into the neural network, which part of the robot it comes from, what comes out, and how it learned.

### ▶ [Open the interactive version](https://dnyanshwalwadkar.github.io/robot-dog-hurdles/learn.html)

[![The interactive page: a walking robot with its ground sensing lit up, beside live bars for all 97 inputs](../media/how/page.png)](https://dnyanshwalwadkar.github.io/robot-dog-hurdles/learn.html)

The live page shows all of this on a walking robot. You can point at any input, switch senses off, watch the score, and train a toy version of PPO by hand.

1. [What goes in: 97 numbers](#1-what-goes-in-97-numbers)
2. [Which senses matter most](#2-which-senses-matter-most)
3. [The network](#3-the-network)
4. [Reinforcement learning](#4-reinforcement-learning)
5. [PPO](#5-ppo)
6. [How we trained it](#6-how-we-trained-it)
7. [What the other skills changed](#7-what-the-other-skills-changed)

This describes the Part 1 walking brain. The later skills use the same 97 inputs plus 8 extra ones.

This guide and the interactive page describe the walking brain as it was first trained. Later it had extra practice against pushes: see [Pushes guide](4_PUSHES.md).

## 1. What goes in: 97 numbers

Fifty times a second, the network reads 97 numbers. Each one belongs to a part of the robot:

![Each sense lit up on the robot](../media/how/senses.png)

| Inputs | Sense | Part of the robot | What it tells the network | What would measure it on a real robot |
|---|---|---|---|---|
| 1–3 | Body speed | Whole body | Speed forward, sideways and up | Nothing directly. It is estimated from the legs and the motion sensor |
| 4–9 | Balance | Middle of the body | How fast it is turning, and which way is up | A motion sensor (IMU): gyroscope and accelerometer |
| 10–11 | Place in the lane | Whole body | Heading, and distance from the middle | A camera or laser scanner that knows the track |
| 12–23 | Joint angles | 12 joints | How far each joint is bent | An angle sensor (encoder) in each motor |
| 24–35 | Joint speeds | 12 joints | How fast each joint is moving | The same encoders |
| 36–47 | Its last decision | Memory | The 12 numbers it chose a moment ago | Kept in the computer |
| 48–49 | Rhythm clock | Memory | A steady beat that says which feet should be in the air | Kept in the computer |
| 50–97 | Ground height | Under and ahead of the body | The ground at 48 points, up to 90 cm ahead | A laser scanner or depth camera |

The joints always come in the same order: front left, front right, rear left, rear right, and for each leg hip, thigh, knee.

In this project, the simulator provides these values exactly. That is easier than real life, where every one of them is noisy or estimated. The code is `make_obs` in [`env.py`](../robodog/core/env.py).

## 2. Which senses matter most

To find out, we switched off one sense at a time, so that it always reported a calm, neutral value, and ran 300 real courses for each.

![Runs finished with each sense switched off](../media/how/senses_off.png)

- **Body speed and the rhythm clock are vital to this network.** Without either, it never finishes.
- **Ground height matters most on stairs.** Without it, the robot finished 0 of 100 stair courses, but 95 of 100 on low blocks.
- **Joint speeds hardly matter.** It can mostly work them out from the rest.

This shows what *this* network relies on. A network trained from the start without a sense might learn to manage. The numbers are in [`docs/senses.json`](../docs/senses.json).

## 3. The network

![97 inputs, layers of 256 and 128 neurons, 12 outputs](../media/how/network.png)

Each neuron multiplies every number from the layer before by a weight, adds them up, and passes the result on. **Learning means changing those weights. Nothing else about the robot changes.**

The 12 outputs are target angles, one for each motor. A simple spring-like formula, not the network, then pulls each joint towards its target.

## 4. Reinforcement learning

Nobody shows the robot how to walk. It acts, gets points, and changes so that it earns more.

```mermaid
flowchart LR
    S["Sense<br/>97 numbers"] --> A["Act<br/>12 motor angles"]
    A --> M["Move<br/>physics decides what happens"]
    M --> R["Score<br/>points won or lost"]
    R -->|"50 times a second"| S
    R -.->|"every 6,144 decisions"| L["Learn<br/>PPO adjusts the weights"]
    L -.-> A
```

The points come from 13 rules, written by hand in `_reward` in [`env.py`](../robodog/core/env.py):

| Earns points | Loses points |
|---|---|
| Walking at 0.7 m/s | Bouncing |
| Making progress | Wobbling |
| Staying in the lane | Tilting |
| Keeping the trot rhythm | Jerky decisions |
| Lifting feet over the ground | Wasted energy |
| | Odd leg poses |
| | Sliding feet |
| | Hitting shins |

Falling costs an extra point and ends the run. The rules say what we want, not how to do it. The one real hint about how to walk is the rhythm.

What that looks like, on a course with tiny 2 cm hurdles (60 runs each):

| Brain | Points per second | What it does | Finished |
|---|---|---|---|
| Untrained | 1.1 | Stands there and goes nowhere | 0% |
| After 1 minute | 3.2 | Steps forward, then falls after about 4 seconds | 0% |
| Fully trained | 4.7 | Walks to the finish | 100% |

## 5. PPO

PPO (Proximal Policy Optimization) is the method that turns points into better weights. One round:

1. **Practise.** 256 robots each make 24 decisions, with some randomness so that they try new things. That is 6,144 decisions.
2. **Compare.** A second network, the *critic*, predicts how many points to expect. An action that did better than expected is good. The difference is called the *advantage*.
3. **Adjust.** Make the good actions more likely, and the bad ones less likely.
4. **Not too far.** Stop pushing on an action once its chance has changed by about 20%. This is the "proximal" part.
5. **Repeat** about 3,000 times.

Here is PPO on a toy problem with a single action. The grey hills show how many points each choice earns, but the learner can't see them. It only knows the scores of the choices it tried: blue did better than average, orange did worse.

![PPO finding the top of a hill in ten rounds, and the clip](../media/how/ppo.png)

**Why the clip?** The last chart shows it: past 1.2×, there is nothing more to gain by pushing. That keeps each step small. In a toy this easy, big jumps are actually faster. With 12 joints and 60,000 weights, one lucky round could wreck a walk that already works.

**It can get stuck.** Start the toy on the small hill and it stays there, because it stops trying anything else. Our robot did the same when it first "learned" to get up by lying still. [Try it on the live page](https://dnyanshwalwadkar.github.io/robot-dog-hurdles/learn.html#s5) with the "Bad start" button.

## 6. How we trained it

| | |
|---|---|
| Practice | About 18 million decisions, or 100 hours of simulated walking |
| Time | About 50 minutes on 2 processor cores, with no graphics card |
| Physics | MuJoCo, 250 steps a second, 256 robots at once |
| Learning | PPO from Stable-Baselines3 |

**Start easy, get harder.** Every robot began on obstacles just 1 to 2 cm tall. Finishing a course made its next one a little taller. Failing early made it lower. This is called a *curriculum*.

![Difficulty and distance covered during training](../media/training/walk.png)

<details>
<summary>All the settings</summary>

| Setting | Value |
|---|---|
| Decisions per round | 256 robots × 24 steps = 6,144 |
| Reuse of each round | Up to 5 passes in batches of 1,536, stopping early if the network changes too much |
| Clip range | 0.2 |
| Looking ahead (gamma) | 0.99: points 1 second away count for about 60% |
| Advantage smoothing (lambda) | 0.95 |
| Learning rate | 0.0005 at first, falling as it learned |
| Exploration noise | 0.74 at the start, 0.23 by the end |
| Critic | A second network of the same shape, used only in training |

They are all in [`train.py`](../robodog/walk/train.py).
</details>

## 7. What the other skills changed

| Skill | Extra inputs | Main change |
|---|---|---|
| Jumping | None | Points for height and air time near an obstacle |
| Steering | The speed and turn you ask for | Points for matching the order |
| Crawling | Distance to the next bar, its height, and where it ends | Touching a bar ends the run |
| Backflip | A timer, and how far it has turned | Practice began in weak gravity |
| Solving a maze | A second small network sees 24 laser distances and remembers where it has been | It gives orders to the steering brain |
| Camera | A 16 × 12 depth picture and a memory, *instead of* the 48 ground heights | It copied the walker, rather than learning from points |
| Ready for reality | Same as steering | Noisy, late and different for every robot |

Results and graphs for each are in [Skills guide](3_SKILLS.md).

## Where to look in the code

| Idea | Code |
|---|---|
| The 97 inputs | `make_obs` in [`env.py`](../robodog/core/env.py) |
| The rewards | `_reward` in [`env.py`](../robodog/core/env.py) |
| The curriculum | `step_wait` in [`env.py`](../robodog/core/env.py) |
| The network and PPO | [`train.py`](../robodog/walk/train.py) |
| The interactive page | `docs/learn.html`, `docs/learn-sim.js` |
| The figures here | [`plot_how.py`](../robodog/tools/plot_how.py) |

New to all this? [Walking guide](1_WALKING.md) walks through building it step by step, with experiments to try.
