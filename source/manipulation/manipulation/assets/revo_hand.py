"""Hand-only Revo asset configurations loaded from local USD files."""

from ._revo_common import HAND_ACTUATOR, articulation_cfg

RIGHT_HAND_CFG = articulation_cfg(
    "right_hand.usd",
    {
        "hand": HAND_ACTUATOR,
    },
)
"""Configuration for the standalone right hand USD."""

REVO3_LEFT_HAND_CFG = articulation_cfg(
    "revo3_usd/revo3_left.usd",
    {
        "hand": HAND_ACTUATOR,
    },
)
"""Configuration for the standalone Revo3 left hand USD."""

REVO3_RIGHT_HAND_CFG = articulation_cfg(
    "revo3_usd/revo3_right.usd",
    {
        "hand": HAND_ACTUATOR,
    },
)
"""Configuration for the standalone Revo3 right hand USD."""
