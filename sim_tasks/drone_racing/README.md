# Drone racing

<p align="center"><img src="../../assets/news/pcp_drone_racing.gif" alt="A simulated quadrotor races through green gates; the full-screen flight shrinks into a three-by-three grid of nine random layouts, all flown by the same code and all finishing in about 5.9 s. Then a turn plays, mostly in slow motion, next to the policy's code, with the lines that run highlighted" width="100%"></p>
<p align="center"><sub>This policy in simulation: one flight, nine random layouts flown in sync, then a turn, mostly in slow motion, next to the code that flies it.</sub></p>

**Task.** Fly a quadrotor through four gates in order, as fast as possible, on the Level 2 track of the TUM drone
racing benchmark. Every flight moves the gates by up to 15 cm and turns them by up to 11°, shifts the poles, the start
pose and the drone's mass, and random forces push the drone.<br>
**What the program does.** It finds the gates' square openings and the poles in the onboard image (colour, contours,
and a robust Gauss–Newton fit of the 40 cm square), keeps its own estimate of where it is and where the gates and poles
are with a Kalman filter that predicts from the commands it has already sent, and follows a spline race line through
the four gates, bending it as its estimates change. Mid-turn, when no gate passes its checks, it flies on its
predictions until a gate is in view again.

| | |
| --- | --- |
| Simulator | [lsy_drone_racing](https://github.com/learnsyslab/lsy_drone_racing) Level 2 on Crazyflow, from the fork [ang-weilun/lsy_drone_racing](https://github.com/ang-weilun/lsy_drone_racing) at `b1760ff` |
| Policy input | one 320×240 RGB image from the drone's forward camera, every 20 ms. No position, velocity, attitude, IMU, gate or pole positions, and no judge's gate counter |
| Policy output | `[roll, pitch, yaw, thrust]`: target roll, pitch and absolute yaw (rad) and collective thrust (N) |
| Execution | one command every 20 ms (attitude control mode); the simulator's onboard controller tracks it |
| Demonstrations | 50 flights of an RL racing policy that reads the full simulator state. The code was written from their onboard images, commands and segment boundaries only |
| Development | written by a coding agent, then tuned on development flights (onboard images, its own commands and estimates, and the lap outcome; never the simulator's pose); frozen before validation (layouts 6001–6050) and test |
| Result | 94 of 100 unseen random layouts (7001–7100, run once); mean lap 5.88 s over the 94 finished laps, from take-off to the last gate. Every call under 8 ms on one CPU core (max 7.59 ms, p99 3.64 ms). In simulation |
| Runtime code | 1361 lines (blank lines not counted) |

## Files

[`policy/`](policy) holds the files the policy runs with.

| File | What it is |
| --- | --- |
| [`policy.py`](policy/policy.py) | The policy: take-off and look-around, gate-passing decisions, timing along the race line, tilt and thrust |
| [`sight.py`](policy/sight.py) | Gate openings and poles from the image: colour, contours, robust square fit, consistency checks |
| [`observer.py`](policy/observer.py) | Kalman filter over the drone, the four gates and the four poles: predicts from the issued commands, corrects with sightings that pass a Mahalanobis gate |
| [`line.py`](policy/line.py) | The race line: a spline through the four gates, bent as the estimates change, with room around the poles |
| [`geom.py`](policy/geom.py) | Camera calibration, the nominal track and start, rotations |
| [`settings.json`](policy/settings.json) | Fitted and tuned parameters: command-to-tilt response, heading lag, thrust response, path timing |
| [`FROZEN.json`](policy/FROZEN.json) | SHA-256 hashes of the files above when the policy was frozen |

[`eval_drone.py`](eval_drone.py) flies the policy and scores it.

## Run

```bash
git clone https://github.com/ang-weilun/lsy_drone_racing.git
cd lsy_drone_racing && git checkout b1760ff
pip install -e ".[sim]" opencv-python-headless scipy          # Python 3.12
cd /path/to/pixel-code-policy-repo
MUJOCO_GL=egl JAX_PLATFORMS=cpu python sim_tasks/drone_racing/eval_drone.py --repo /path/to/lsy_drone_racing --seeds 7001-7100
```

It prints one line per flight and a summary (flights finished, mean lap of the finished ones, slowest call). We used
Python 3.12.4 with crazyflow 0.1.0, drone-models 0.1.0, MuJoCo 3.9.0, JAX 0.10.1 on CPU, gymnasium 1.3.0, NumPy 2.4.6,
SciPy 1.17.1 and OpenCV 5.1.0, rendering with Mesa's software rasterizer
(`LIBGL_ALWAYS_SOFTWARE=1 EGL_PLATFORM=surfaceless`).

The result above comes from our scored run. It used the same environment, observation and call order, with the policy
in a separate process pinned to one CPU core for timing; `eval_drone.py` runs it in the same process. We checked the
script on development layouts 13005–13007 (all three finished, 5.80, 5.84 and 5.92 s) and have not re-run the 100 test
layouts with it.
