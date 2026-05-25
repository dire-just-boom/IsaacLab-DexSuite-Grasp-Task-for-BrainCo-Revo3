"""Bimanual Tianji asset configurations loaded from local USD files."""

from ._revo_common import ARM_ACTUATOR, HAND_ACTUATOR, articulation_cfg

TIANJI_REVO3_BIMANUAL_CFG = articulation_cfg(
    "Tianji_Revo3_Bimanual.usd",
    {
        "arms": ARM_ACTUATOR,
        "hands": HAND_ACTUATOR,
    },
)
"""Configuration for the Tianji Revo3 bimanual robot."""

