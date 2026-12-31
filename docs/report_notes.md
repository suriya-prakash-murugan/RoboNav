# Report notes

## Why we wrote our own simulator
- PPO may need about 1 million steps of 0.1 s, or about 28 hours in real time.
- Gazebo at normal speed gives 10 steps/s. Our simulator: ____ steps/s (measure in step 9).
- It resets instantly, repeats exactly with the same seed, and runs many copies in parallel.
- A slow wheeled robot on a flat floor needs very little physics.
- Cost: no wheel slip, motor behaviour or realistic sensor noise.
- So we train in our simulator and test in Gazebo.

## What is reused on the real robot
- Reused: goal geometry, observation builder, policy, safety supervisor, state machine.
- Simulator only: kinematics, world, lidar.

## Handling complex robots and environments
- Use a physics engine instead of writing the physics.
- Gazebo: full ROS 2 systems. MuJoCo: arms, legs, contact.
  Isaac Sim / Isaac Lab: many parallel robots, realistic cameras.
- We supply the robot file (URDF, MJCF or USD), the world, and the RL code.
- Randomise friction, motors and sensors so the policy tolerates simulator errors.

## Sim-to-real choices
- LiDAR runs at 5 Hz and control at 10 Hz, so each scan is used twice.
  Measured in Gazebo: 4.994 Hz.
- The policy never sees perfect simulator information such as clearance.
- Training and deployment share the same observation code.

## Limits
- LiDAR and odometry only: the policy can get stuck in U-shaped dead ends.
- The safety supervisor is software, not a certified safety system.

- Our simulator: 6,633 steps/s (measured, one env, random actions),
  about 660x real time.

## Reducing PPO collisions
- Baseline PPO crashed in about 5% of rooms, mostly by clipping obstacles 40-90 degrees to the side.
- Higher collision and proximity penalties did not help.
- Larger batches, more steps, reward scaling and gamma 0.99 (changed together) did.

## Supervisor deadlock
- The first supervisor removed all crashes, but champion success fell from 97 to 89.
- Cause: the policy kept asking to pass closer than the 5 cm margin and never changed its mind.
- Fix: when no forward speed is safe, turn on the spot away from the nearest obstacle.
- Lesson: measure a safety layer on success as well as crashes.

## Failure tests
- 10 injected faults: the robot never crashes and records the reason for each safety stop.
- They found a real bug: a NaN position made the PPO network raise an error and ended the
  program before the supervisor could react. Observations with NaN are now rejected.