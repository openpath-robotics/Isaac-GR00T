"""Connectivity + latency test for the openarm GR00T policy server.

Sends dummy observations in the exact format the real client uses (3 cameras +
8-dim state + language) and reports round-trip latency and payload size. Useful
to verify the server is reachable and to measure the effect of JPEG compression
WITHOUT a real robot.

Run on the robot PC (or any machine that can reach the server):

    python test_server.py --host 10.125.67.21          # same LAN
    python test_server.py --host 100.122.31.85          # over Tailscale
    python test_server.py --host <ip> --n 20            # more iterations

Uses the repo's gr00t.policy.server_client, so JPEG compression is active iff
both this machine and the server have OpenCV installed.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from gr00t.policy.server_client import MsgSerializer, PolicyClient

CAMERA_KEYS = ["front", "wrist", "center"]
HEIGHT = WIDTH = 224


def _scene_like_image(seed: int) -> np.ndarray:
    """A mildly-structured (1,1,H,W,3) uint8 image so JPEG size is realistic
    (zeros would compress unrealistically well, pure noise unrealistically badly)."""
    rng = np.random.RandomState(seed)
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    img = np.stack(
        [
            (yy / HEIGHT) * 255,
            (xx / WIDTH) * 255,
            ((yy + xx) / (HEIGHT + WIDTH)) * 255,
        ],
        axis=-1,
    )
    # a few solid blocks to mimic objects
    for _ in range(5):
        y0, x0 = rng.randint(0, HEIGHT - 40), rng.randint(0, WIDTH - 40)
        img[y0 : y0 + 40, x0 : x0 + 40] = rng.randint(0, 255, 3)
    return img.clip(0, 255).astype(np.uint8)[None, None]


def make_dummy_obs(lang: str) -> dict:
    return {
        "video": {cam: _scene_like_image(i) for i, cam in enumerate(CAMERA_KEYS)},
        "state": {
            "arm": np.zeros((1, 1, 7), dtype=np.float32),
            "gripper": np.zeros((1, 1, 1), dtype=np.float32),
        },
        "language": {"annotation.human.task_description": [[lang]]},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True, help="server IP (LAN or Tailscale)")
    parser.add_argument("--port", type=int, default=5555)
    parser.add_argument("--n", type=int, default=10, help="number of timed inference calls")
    parser.add_argument("--lang", default="wipe the blue marker on the whiteboard")
    args = parser.parse_args()

    # report whether JPEG compression will be active on this side
    cv2_ok = MsgSerializer._cv2() is not None
    print(f"[TEST] OpenCV available (JPEG compression): {cv2_ok}")

    print(f"[TEST] Connecting to {args.host}:{args.port} ...")
    client = PolicyClient(host=args.host, port=args.port)
    if not client.ping():
        print("[TEST] ping FAILED — check IP / port / firewall / server running")
        return
    print("[TEST] ping: OK")

    obs = make_dummy_obs(args.lang)
    payload = MsgSerializer.to_bytes({"observation": obs, "options": None})
    print(f"[TEST] observation payload: {len(payload) / 1024:.0f} KB "
          f"({'JPEG-compressed' if cv2_ok else 'raw npy — install opencv to compress'})")

    print(f"[TEST] Sending {args.n} dummy observations ...")
    times = []
    for i in range(args.n):
        t = time.time()
        action, _info = client.get_action(obs)
        dt = (time.time() - t) * 1000
        times.append(dt)
        print(f"  call #{i:2d}: {dt:6.0f} ms")

    warm = times[1:] if len(times) > 1 else times  # drop first (warm-up)
    print(f"[TEST] latency: avg {np.mean(warm):.0f} ms | min {np.min(warm):.0f} | max {np.max(warm):.0f}")
    print(f"[TEST] action keys: {list(action.keys())}")
    for k, v in action.items():
        print(f"[TEST]   action['{k}'] shape: {np.asarray(v).shape}")
    print(f"[TEST]   action['arm'][0][0] (first step): {np.round(np.asarray(action['arm'])[0][0], 3)}")


if __name__ == "__main__":
    main()
