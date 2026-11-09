import argparse
import json
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("evaluation", type=Path)
parser.add_argument("--seed", type=int, choices=(71001, 71004), default=71001)
parser.add_argument("--speed", type=float, default=0.35)
args = parser.parse_args()
if args.speed <= 0:
    parser.error("--speed must be positive")
case = json.loads((args.evaluation / f"case_{args.seed}.json").read_text())
trace = case["trace"]
model = mujoco.MjModel.from_xml_path(str(args.evaluation / "opponent_scene.xml"))
data = mujoco.MjData(model)
model.geom("paddle_contact").rgba[:] = [0.15, 0.75, 0.93, 1]
robot_ids = [
    model.joint(n).qposadr.item() for n in ["rail_joint", *[f"joint{i}" for i in range(1, 7)]]
]
opp_ids = [model.joint(f"opponent_{n}").qposadr.item() for n in ["x", "y", "z", "yaw", "pitch"]]
ball_idx = model.joint("ball_free").qposadr.item()
times = np.array([r["time"] for r in trace])
substeps = [s for r in trace for s in r["robot_substeps"]]
robot_t = np.array([s["time"] for s in substeps])
robot_q = np.array([s["q"] for s in substeps])
opp_q = np.array([r["opponent_q"] for r in trace])
ball_samples = {r["time"]: r["ball_position"] for r in trace}
for r in trace:
    for s in r["physics_contact_samples"]:
        ball_samples[s["timestamp"]] = s["position"]
for e in case["opponent_events"]:
    if e["kind"] in ("contact", "release"):
        ball_samples[e["time"]] = e["position"]
ball_t = np.array(sorted(ball_samples))
ball_q = np.array([ball_samples[t] for t in ball_t])


def sample(t, ts, values):
    return [np.interp(t, ts, column) for column in values.T]


with mujoco.viewer.launch_passive(model, data) as viewer:
    viewer.cam.lookat[:] = [0, 0, 0.83]
    viewer.cam.distance = 4.8
    viewer.cam.azimuth = 112
    viewer.cam.elevation = -27
    start = time.monotonic()
    while viewer.is_running():
        phase = ((time.monotonic() - start) * args.speed) % (times[-1] + 0.45)
        t = min(max(phase, times[0]), times[-1])
        with viewer.lock():
            data.qpos[robot_ids] = sample(t, robot_t, robot_q)
            data.qpos[opp_ids] = sample(t, times, opp_q)
            data.qpos[ball_idx : ball_idx + 3] = sample(t, ball_t, ball_q)
            data.time = t
            mujoco.mj_forward(model, data)
        viewer.sync()
        time.sleep(1 / 90)
