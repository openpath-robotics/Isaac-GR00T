"""Openarm real-robot client for the GR00T policy server.

Runs on the ROBOT PC. Captures camera + joint observations, sends them to the
GR00T policy server over ZMQ/TCP, and streams the predicted ABSOLUTE joint
targets back to the robot.

Adapted from gr00t/eval/real_robot/SO100/eval_so100.py for openarm:
  - 3 cameras: front / wrist / center
  - state/action: arm (7 joints) + gripper (1)
  - actions are ABSOLUTE joint positions (trained with use_delta_actions=False)

Fill in the three places marked `TODO(openarm SDK)` with your robot/camera API.

Usage (on robot PC):
    python eval_openarm_client.py \
        --policy-host <GPU_SERVER_IP> --policy-port 5555 \
        --lang "wipe the blue marker on the whiteboard" \
        --execute-steps 8
"""

from __future__ import annotations

import argparse
import time
from typing import Any

import numpy as np

from gr00t.policy.server_client import PolicyClient

# Openarm joint order — MUST match the order used in the training dataset's `state`/`actions`.
ARM_JOINTS = [
    "L_joint_0",
    "L_joint_1",
    "L_joint_2",
    "L_joint_3",
    "L_joint_4",
    "L_joint_5",
    "L_joint_6",
]
GRIPPER = "L_gripper"

# GR00T camera names (modality.json video keys) — order is irrelevant, keys must match.
CAMERA_KEYS = ["front", "wrist", "center"]


def _add_batch_time_dims(obs: dict) -> dict:
    """GR00T server expects (batch=1, time=1, ...); apply the extra-dim twice."""

    def add_one(d):
        for k, v in d.items():
            if isinstance(v, np.ndarray):
                d[k] = v[np.newaxis, ...]
            elif isinstance(v, dict):
                d[k] = add_one(v)
            else:
                d[k] = [v]
        return d

    return add_one(add_one(obs))


class OpenarmAdapter:
    """Bridges raw robot I/O and the GR00T VLA observation/action format."""

    def __init__(self, policy_client: PolicyClient):
        self.policy = policy_client

    def obs_to_policy_inputs(self, obs: dict[str, Any]) -> dict:
        """Raw obs dict -> GR00T model input (video / state / language)."""
        model_obs = {
            # (1) cameras: each value is an HxWx3 uint8 RGB array
            "video": {cam: obs[cam] for cam in CAMERA_KEYS},
            # (2) state: 7 arm joints + 1 gripper, same units (rad) as training
            "state": {
                "arm": np.array([obs[j] for j in ARM_JOINTS], dtype=np.float32),
                "gripper": np.array([obs[GRIPPER]], dtype=np.float32),
            },
            # (3) language: the task instruction
            "language": {"annotation.human.task_description": obs["lang"]},
        }
        return _add_batch_time_dims(model_obs)

    def decode_action_chunk(self, chunk: dict, t: int) -> np.ndarray:
        """chunk['arm']:(B,T,7), chunk['gripper']:(B,T,1) -> (8,) absolute target at step t."""
        arm = chunk["arm"][0][t]  # (7,)
        gripper = chunk["gripper"][0][t]  # (1,)
        return np.concatenate([arm, gripper], axis=0)  # (8,)

    def get_action(self, obs: dict) -> list[np.ndarray]:
        """Query the server, return a list of (8,) absolute joint targets (one per model step)."""
        model_input = self.obs_to_policy_inputs(obs)
        action_chunk, _info = self.policy.get_action(model_input)
        horizon = action_chunk["arm"].shape[1]  # (B, T, D) -> T == 16
        return [self.decode_action_chunk(action_chunk, t) for t in range(horizon)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy-host", required=True, help="GPU server IP")
    parser.add_argument("--policy-port", type=int, default=5555)
    parser.add_argument("--lang", default="wipe the blue marker on the whiteboard")
    parser.add_argument("--execute-steps", type=int, default=8,
                        help="how many of the 16 predicted steps to execute before re-querying")
    parser.add_argument("--fps", type=int, default=30)
    args = parser.parse_args()

    # ---- connect to the model server ----
    policy_client = PolicyClient(host=args.policy_host, port=args.policy_port)
    assert policy_client.ping(), "Cannot reach GR00T server — check IP/port/firewall"
    adapter = OpenarmAdapter(policy_client)
    print(f"Connected to GR00T server {args.policy_host}:{args.policy_port}")

    # ---- TODO(openarm SDK): connect cameras + robot ----
    # cams = OpenarmCameras(...)          # front / wrist / center, output 224x224 RGB
    # robot = OpenarmRobot(...); robot.enable(); robot.move_to_home()
    raise NotImplementedError("Wire up your openarm camera/robot SDK below, then remove this line.")

    period = 1.0 / args.fps
    while True:
        # ---- TODO(openarm SDK): read observation ----
        obs = {
            "front":  None,   # cams.read("front")  -> (224,224,3) uint8 RGB
            "wrist":  None,   # cams.read("wrist")
            "center": None,   # cams.read("center")
            # joint positions in radians, same order/units as training:
            # **{j: robot.get_joint(j) for j in ARM_JOINTS}, GRIPPER: robot.get_gripper(),
            "lang": args.lang,
        }

        actions = adapter.get_action(obs)  # list of (8,) absolute targets, len 16

        for target in actions[: args.execute_steps]:
            tic = time.time()
            # ---- TODO(openarm SDK): apply absolute joint target ----
            # robot.set_joint_positions(target[:7]); robot.set_gripper(target[7])
            dt = time.time() - tic
            if dt < period:
                time.sleep(period - dt)


if __name__ == "__main__":
    main()
