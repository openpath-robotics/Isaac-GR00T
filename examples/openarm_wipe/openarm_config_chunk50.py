"""GR00T modality config for openarm wipe — CHUNK = 50 (pi0-style).

Same as openarm_config.py but predicts a 50-step action chunk instead of 16.
The base GR00T-N1.6-3B action head natively supports up to action_horizon=50, so
all 50 steps get supervised when trained with this config (use_delta_actions off,
absolute joint targets — identical to the openpi 0608_wipe setup, just a longer chunk).

Use this for training:  --modality-config-path examples/openarm_wipe/openarm_config_chunk50.py
"""

from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import (
    ActionConfig,
    ActionFormat,
    ActionRepresentation,
    ActionType,
    ModalityConfig,
)

# Predict a 50-step action chunk (model's max action_horizon). pi0 used 50.
ACTION_HORIZON = list(range(50))

# NON_EEF + DEFAULT + ABSOLUTE == joint-space absolute targets (same as pi0 here).
_joint_absolute = ActionConfig(
    rep=ActionRepresentation.ABSOLUTE,
    type=ActionType.NON_EEF,
    format=ActionFormat.DEFAULT,
)

openarm_config = {
    "video": ModalityConfig(
        delta_indices=[0],
        modality_keys=["front", "wrist", "center"],
    ),
    "state": ModalityConfig(
        delta_indices=[0],
        modality_keys=["arm", "gripper"],
    ),
    "action": ModalityConfig(
        delta_indices=ACTION_HORIZON,
        modality_keys=["arm", "gripper"],
        action_configs=[_joint_absolute, _joint_absolute],
    ),
    "language": ModalityConfig(
        delta_indices=[0],
        modality_keys=["annotation.human.task_description"],
    ),
}

register_modality_config(openarm_config, embodiment_tag=EmbodimentTag.NEW_EMBODIMENT)
