# Openarm Wipe — GR00T N1.6 Finetuning

Finetune GR00T N1.6 on the openarm wipe dataset, matching the openpi `0608_wipe`
setup: **joint-space control, ABSOLUTE joint targets, no wrench**.

| | openpi (`0608_wipe`) | GR00T (here) |
|---|---|---|
| state | `state` 8-dim (7 joint + gripper) | `state` → `arm` (0:7) + `gripper` (7:8) |
| action | 8-dim absolute joint | `NON_EEF` / `DEFAULT` / `ABSOLUTE` |
| wrench | unused (`wrench_dim=0`) | unused (column kept, not mapped) |
| cameras | image / left_wrist / center | front / wrist / center |
| images | PNG bytes in parquet | mp4 videos |

## 1. Convert the dataset

The source dataset stores frames as PNG bytes inside the parquet files; GR00T needs
mp4 videos + `modality.json` + `stats.json`. `convert_to_gr00t.py` produces all of it.
(Shrinks ~31 GB → ~300 MB; the source is left untouched.)

```bash
cd ~/Isaac-GR00T/examples/openarm_wipe

uv run --no-project \
    --with av --with pillow --with pandas --with pyarrow --with numpy --with tqdm \
    python convert_to_gr00t.py \
    --src /home/kimminju/data/0608_wipe_lerobot \
    --dst /home/kimminju/data/0608_wipe_gr00t \
    --workers 8
# add --limit 2 for a quick smoke test
```

Output layout (`/home/kimminju/data/0608_wipe_gr00t`):

```
meta/{info.json, modality.json, stats.json, episodes.jsonl, tasks.jsonl}
data/chunk-000/episode_XXXXXX.parquet                                 # image columns dropped
videos/chunk-000/observation.images.{front,wrist,center}/episode_XXXXXX.mp4
```

## 2. Finetune

`openarm_config.py` registers the modality config under `NEW_EMBODIMENT`.

```bash
cd ~/Isaac-GR00T

CUDA_VISIBLE_DEVICES=0 NUM_GPUS=1 uv run bash examples/finetune.sh \
    --base-model-path nvidia/GR00T-N1.6-3B \
    --dataset-path /home/kimminju/data/0608_wipe_gr00t \
    --modality-config-path examples/openarm_wipe/openarm_config.py \
    --embodiment-tag NEW_EMBODIMENT \
    --output-dir /tmp/openarm_wipe_finetune
```

## 3. Open-loop eval

```bash
cd ~/Isaac-GR00T

uv run python gr00t/eval/open_loop_eval.py \
    --dataset-path /home/kimminju/data/0608_wipe_gr00t \
    --embodiment-tag NEW_EMBODIMENT \
    --model-path /tmp/openarm_wipe_finetune/checkpoint-10000 \
    --traj-ids 0 --action-horizon 16 --steps 400
```

## Notes

- **Want delta actions instead?** In `openarm_config.py` set the arm's `rep` to
  `ActionRepresentation.RELATIVE`, then regenerate relative stats:
  `uv run python gr00t/data/stats.py /home/kimminju/data/0608_wipe_gr00t NEW_EMBODIMENT`
  (writes `meta/relative_stats.json`). The gripper can stay `ABSOLUTE`.
- **Other dataset (`pi0_0615_new_force_test_lerobot`)?** Same scripts. It has only
  `left_wrist_image`, so trim `CAMERA_MAP` in the converter and the `video` keys in
  `openarm_config.py` to `["wrist"]`.
- **Including wrench later?** GR00T has no force modality, so concatenate `wrench`
  into the `state` column (8→14) during conversion and extend `STATE_GROUPS`.
