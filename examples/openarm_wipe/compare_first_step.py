"""Compare, at the FIRST frame of an episode, the model's prediction against the
dataset using the dataset's OWN images + state (not the robot's cameras).

This isolates the model: if the predicted action ~= ground-truth action here, the
model + pipeline are correct, and any real-robot discrepancy is a camera/input issue.

Usage:
    python examples/openarm_wipe/compare_first_step.py \
        --model-path /home/kimminju/ckpt/openarm_wipe_gr00t/checkpoint-18000 \
        --dataset-path /home/kimminju/data/0608_wipe_gr00t \
        --traj-id 0
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
from gr00t.data.dataset.sharded_single_step_dataset import extract_step_data
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.eval.open_loop_eval import parse_action_gr00t, parse_observation_gr00t
from gr00t.policy.gr00t_policy import Gr00tPolicy


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--dataset-path", required=True)
    parser.add_argument("--traj-id", type=int, default=0)
    parser.add_argument("--embodiment-tag", default="new_embodiment")
    args = parser.parse_args()

    embodiment_tag = EmbodimentTag(args.embodiment_tag)
    policy = Gr00tPolicy(
        embodiment_tag=embodiment_tag,
        model_path=args.model_path,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    modality = policy.get_modality_config()
    loader = LeRobotEpisodeLoader(
        dataset_path=args.dataset_path,
        modality_configs=modality,
        video_backend="pyav",
    )

    traj = loader[args.traj_id]
    state_keys = modality["state"].modality_keys
    action_keys = modality["action"].modality_keys

    # build the step-0 observation from the DATASET (real image + real state)
    mod_no_action = {k: v for k, v in modality.items() if k != "action"}
    data_point = extract_step_data(traj, 0, mod_no_action, embodiment_tag)
    obs = {}
    for k, v in data_point.states.items():
        obs[f"state.{k}"] = v
    for k, v in data_point.images.items():
        obs[f"video.{k}"] = np.array(v)
    for lang_key in modality["language"].modality_keys:
        obs[lang_key] = data_point.text
    parsed = parse_observation_gr00t(obs, modality)

    pred_chunk = parse_action_gr00t(policy.get_action(parsed)[0])

    # ground-truth from the dataset
    state0 = np.concatenate([np.asarray(traj[f"state.{k}"].iloc[0]).ravel() for k in state_keys])
    gt0 = np.concatenate([np.asarray(traj[f"action.{k}"].iloc[0]).ravel() for k in action_keys])
    pred0 = np.concatenate([np.atleast_1d(pred_chunk[f"action.{k}"][0]).ravel() for k in action_keys])

    deg = np.rad2deg
    print(f"\n=== Episode {args.traj_id}, first frame — task: \"{data_point.text}\" ===")
    print(f"{'idx':>4} {'state(현재)':>12} {'GT action[0]':>13} {'pred action[0]':>15} {'|pred-GT|':>10}")
    n_arm = len(state0) - 1  # last entry is gripper
    for i in range(len(state0)):
        label = f"J{i}" if i < n_arm else "grip"
        s, g, p = state0[i], gt0[i], pred0[i]
        if i < n_arm:  # joints: show degrees
            print(f"{label:>4} {deg(s):11.1f}° {deg(g):12.1f}° {deg(p):14.1f}° {abs(deg(p)-deg(g)):9.1f}°")
        else:          # gripper: raw
            print(f"{label:>4} {s:12.3f} {g:13.3f} {p:15.3f} {abs(p-g):10.3f}")

    mae_deg = np.mean(np.abs(deg(pred0[:n_arm]) - deg(gt0[:n_arm])))
    print(f"\narm MAE (pred vs GT, first step): {mae_deg:.2f}°")
    print("→ 작으면(수°) 모델 OK. 크면 입력(이미지)이 학습과 다른 것.")


if __name__ == "__main__":
    main()
