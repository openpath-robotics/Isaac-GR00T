"""GR00T modality config for the openarm wipe dataset (single left arm, no wrench).

Mirrors the openpi `0608_wipe` setup: joint-space control, ABSOLUTE joint targets.
Passed to the finetune launcher via `--modality-config-path`; importing this module
registers the config under the NEW_EMBODIMENT tag.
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

# Predict a 16-step action chunk (relative to the current frame).
ACTION_HORIZON = list(range(16))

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
