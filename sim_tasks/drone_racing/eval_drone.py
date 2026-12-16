"""Fly the drone-racing Pixel Code Policy on TUM lsy_drone_racing Level 2 (Crazyflow), from onboard RGB only.

Every 20 ms the policy receives one 320x240 RGB frame from the drone's forward camera, as {"fpv": frame}, and returns
[roll, pitch, yaw, thrust]: target roll, pitch and absolute yaw in radians, collective thrust in newtons. It never
receives the drone's position, velocity, attitude, IMU readings, the gate or pole layout, the seed or the judge's gate
counter. The simulator state is used only to score: a lap counts when the judge reports all four gates passed, and
the lap time is the time of the last step (take-off included). Each flight starts a fresh policy.

    python sim_tasks/drone_racing/eval_drone.py --repo /path/to/lsy_drone_racing --seeds 7001-7100 --out drone.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import crazyflow  # noqa: F401  (load the simulator before SciPy)
import gymnasium
import numpy as np
from gymnasium.wrappers.jax_to_numpy import JaxToNumpy
from lsy_drone_racing.utils import load_config

POLICY = Path(__file__).resolve().parent / "policy"
CONFIG = {"env": {"freq": 50, "control_mode": "attitude"}, "sim": {"drone_model": "cf21B_500"}}


class ScoreOnly(gymnasium.ObservationWrapper):
    """Keep only the judge's gate counter, for scoring. The policy never sees it."""

    def observation(self, observation):
        return {"target_gate": observation["target_gate"]}


def make_env(repo: Path):
    cfg = load_config(repo / "config" / "level2.toml")
    cfg.sim.render = False
    world = gymnasium.make(
        cfg.env.id,
        freq=cfg.env.freq,
        sim_config=cfg.sim,
        sensor_range=cfg.env.sensor_range,
        control_mode=cfg.env.control_mode,
        track=cfg.env.track,
        disturbances=cfg.env.get("disturbances"),
        randomizations=cfg.env.get("randomizations"),
        seed=cfg.env.seed,
    )
    assert cfg.env.freq == 50 and cfg.env.control_mode == "attitude"
    return JaxToNumpy(ScoreOnly(world))


def render_fpv(env) -> np.ndarray:
    """The drone's forward camera (fpv_cam in the Crazyflie model of drone_models), 320 x 240 RGB."""
    core = env.unwrapped
    if not core.data.sim_data.core.mjx_synced:
        core.data, core.sim.mjx_data = core._render_sync(core.data, core.sim.mjx_data)
    img = core.sim.render(mode="rgb_array", camera="fpv_cam:0", width=320, height=240)
    return np.asarray(img, dtype=np.uint8).copy()


def parse_seeds(text: str) -> list[int]:
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def fly(env, seed: int, Policy) -> dict:
    env.reset(seed=seed)
    rgb = render_fpv(env)
    policy = Policy({"fpv": rgb}, {}, CONFIG)
    ms = []
    while True:
        t0 = time.perf_counter()
        action = np.asarray(policy.compute_control({"fpv": rgb}, {}), dtype=np.float64)
        ms.append(1000.0 * (time.perf_counter() - t0))
        assert action.shape == (4,) and np.isfinite(action).all()
        judge, _, terminated, truncated, _ = env.step(action.astype(np.float32))
        gate = int(judge["target_gate"])
        if gate == -1 or terminated or truncated:
            break
        rgb = render_fpv(env)
    ok = gate == -1
    return dict(seed=seed, success=ok, gates_passed=4 if ok else gate, steps=len(ms),
                lap_time_s=round((len(ms) - 1) / 50.0, 2) if ok else None,
                ms_p99=round(float(np.percentile(ms, 99)), 3), ms_max=round(max(ms), 3))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--repo", type=Path, required=True, help="checkout of lsy_drone_racing (for config/level2.toml)")
    ap.add_argument("--seeds", default="7001-7100")
    ap.add_argument("--out", type=Path, default=None, help="optional JSON-lines file, one flight per line")
    a = ap.parse_args()
    sys.path.insert(0, str(POLICY))
    from policy import Policy  # the released program, unchanged

    env = make_env(a.repo)
    flights = []
    try:
        for seed in parse_seeds(a.seeds):
            r = fly(env, seed, Policy)
            flights.append(r)
            print(json.dumps(r), flush=True)
            if a.out:
                with a.out.open("a") as f:
                    f.write(json.dumps(r) + "\n")
    finally:
        env.close()
    laps = [r["lap_time_s"] for r in flights if r["success"]]
    print(json.dumps(dict(flights=len(flights), finished=len(laps),
                          mean_lap_s=round(float(np.mean(laps)), 4) if laps else None,
                          worst_call_ms=max(r["ms_max"] for r in flights))))


if __name__ == "__main__":
    main()
