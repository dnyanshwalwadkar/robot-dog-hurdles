# Using the robot dog with ROS 2

[`ros2/robodog_ros`](../ros2/robodog_ros) turns the simulated dog into a ROS 2 robot. It works with the same tools people use on real robots: **SLAM Toolbox** makes the map, **Nav2** plans and avoids walls, and **RViz** shows it. The trained steering brain does the walking.

[![RViz while the dog explores a maze](../media/ros2.gif)](../media/ros2.mp4)

## How it fits together

```mermaid
flowchart LR
  dog["dog node<br/>physics + trained brain"] -- "/scan, /odom, /tf" --> slam["SLAM Toolbox"]
  slam -- "/map" --> nav["Nav2"]
  slam -- "/map" --> exp["explore node"]
  exp -- "goals" --> nav
  nav -- "/cmd_vel" --> dog
```

| Topic | Type | What |
|---|---|---|
| `/cmd_vel` | `geometry_msgs/Twist` | How fast to walk, sidestep and turn |
| `/scan` | `sensor_msgs/LaserScan` | 360 distances, 10 times a second, with noise |
| `/odom` and TF `odom → base_link` | `nav_msgs/Odometry` | Position from adding up its steps. It drifts on purpose |
| `/imu`, `/joint_states` | `sensor_msgs` | Balance and joints, 25 times a second |
| `/camera/image`, `/camera/depth` | `sensor_msgs/Image` | The head camera, with `camera:=true` |
| `/target` | `geometry_msgs/PoseStamped` | Where this maze's goal is |

## Run it

Tested with ROS 2 Jazzy, installed through [RoboStack](https://robostack.github.io):

```bash
mkdir -p ~/ws/src && ln -s $PWD/ros2/robodog_ros ~/ws/src/ && export ROBODOG=$PWD
pip install mujoco==4.2.0
cd ~/ws && colcon build --packages-select robodog_ros && source install/setup.bash

ros2 launch robodog_ros robodog.launch.py                    # set goals with "2D Goal Pose" in RViz
ros2 launch robodog_ros robodog.launch.py explore:=true      # explore the maze alone, then go to the target
```

Options: `maze:=2..6`, `seed:=1`, `speed:=0.5` (slower clock for slow computers), `camera:=true`, `rviz:=false`.

You can also drive it from the keyboard with `ros2 run teleop_twist_keyboard teleop_twist_keyboard`.

## Results

12 new mazes of 4 × 3 rooms, exploring alone and then going to the target:

| | |
|---|---|
| Mapped the maze and reached the target | 11 of 12. One ran out of time after 200 seconds |
| Stood this far from the target, really | 21 cm, typically (3 to 34 cm) |
| Time | 53 s, typically |
| Counting steps alone would have been | 1.2 m off, typically |

An earlier version managed 8 of 12. Two causes, both worth knowing about:

- **It declared the map finished at the front door.** The map ended exactly at the first doorway, so there were no "unknown" squares next to it. Now everything beyond the map's border counts as unknown.
- **SLAM Toolbox recognised the wrong corridor.** Its loop closing thought two look-alike corridors were the same place, and bent the map. These mazes have no loops, so loop closing is off.

## Good to know

- The node runs without PyTorch. The brain is plain matrix multiplications on [`trained/numpy/steer.npz`](../trained/numpy/steer.npz).
- The `explore` node has a watchdog. If the dog hasn't moved for 10 seconds, it cancels the goal and chooses again.
- On a real robot you would replace the `dog` node with the maker's driver. The other nodes would stay the same, but the settings would need tuning again. We haven't tried it on a real one.
