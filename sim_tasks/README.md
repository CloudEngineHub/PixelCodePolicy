# Simulated tasks

Final Pixel Code Policies for six simulated tasks: plain Python code plus fitted parameters, with no neural
network at inference time. Each policy acts only on what its cameras see (RGB, or depth for Dex-S0) and the
robot's own joint readings (the drone has none: it sees only its onboard camera); it never receives the
simulator's object state.

| Task | Simulator | What the policy sees | Result | Runtime code |
| --- | --- | --- | --- | :---: |
| [Ping-pong juggling](ping_pong_juggling) | MuJoCo (our scene, Franka Panda with a paddle) | 2 RGB cameras + paddle pose | 100% of 100 episodes with ~12 random kicks each | [872 lines](ping_pong_juggling/policy/policy.py) |
| [Pen spinning](pen_spinning) | wuji-mjlab (Wuji Hand 2, MuJoCo Warp) | 2 RGB cameras + 20 joint angles | 85% of 200 episodes with new pens and physics (RL expert: 97%) | [556 lines](pen_spinning/policy/policy.py) |
| [In-hand cube rotation](cube_rotation) | MuJoCo Playground (LEAP hand) | 2 RGB cameras + 16 joint angles | 89.5% of 200 episodes (RL expert: 97.5%) | [654 lines](cube_rotation/policy/policy.py) |
| [Push-T](push_t) | gym-pusht | one 96×96 RGB image + pusher position | 99.0% of 500 episodes (Diffusion Policy: 65.4%) | [1122 lines](push_t/policy/policy.py) |
| [Dex-S0 spray painting](dex_s0_spray) | DexSuite (Sharpa hand) | wrist depth + 22 finger angles + the upstream plan | 90% with a perturbed plan (plan executed as is: 27%) | [583 lines](dex_s0_spray/policy/policy.py) |
| [Drone racing](drone_racing) | lsy_drone_racing Level 2 (Crazyflow quadrotor) | one 320×240 onboard RGB image | 94 of 100 unseen random layouts, mean lap 5.88 s | [1361 lines](drone_racing/policy/policy.py) |

Runtime code counts the nonblank lines of the Python files in each `policy/` folder. All policies use NumPy and
OpenCV; four also use SciPy.

To run them in simulation and reproduce the numbers above, see [`claude_exploration_setup/`](../claude_exploration_setup):
the simulation setup in which Claude explored these tasks.
The drone-racing policy has its own script: [`drone_racing/eval_drone.py`](drone_racing/eval_drone.py).
