"""Arm-plus-hand Revo and Tianji asset configurations loaded from local USD files."""

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

from ._revo_common import ALL_JOINTS_ACTUATOR, ARM_ACTUATOR, HAND_ACTUATOR, articulation_cfg
from .objects import usd_path

TIANJI_REVO3_RIGHT_CFG = articulation_cfg(
    "Tianji_Revo3_Right.usd",
    {
        "arm": ARM_ACTUATOR,
        "hand": HAND_ACTUATOR,
    },
)
"""Configuration for the Tianji Revo3 right arm and hand."""

REVOARM_REVO2_LEFT_CFG = articulation_cfg(
    "revoarm_revo2_left.usd",
    {
        "arm": ARM_ACTUATOR,
        "hand": HAND_ACTUATOR,
    },
)
"""Configuration for the Revoarm Revo2 left arm and hand."""

REVOARM_REVO2_RIGHT_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=usd_path("revoarm_revo2_right.usd"),
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=True,
            max_depenetration_velocity=5.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=0,
            sleep_threshold=0.005,
            stabilization_threshold=0.0005,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.0),
        rot=(1.0, 0.0, 0.0, 0.0),
        joint_pos={
            "arm_joint1": 0.0,
            "arm_joint2": 0.0,
            "arm_joint3": 0.0,
            "arm_joint4": 1.2,
            "arm_joint5": 0.0,
            "arm_joint6": 0.0,
            "arm_joint7": 0.0,
            "right_thumb_metacarpal_joint": 1.0,
            "right_thumb_proximal_joint": 0.0,
            "right_thumb_distal_joint": 0.0,
            "right_index_proximal_joint": 0.0,
            "right_index_distal_joint": 0.0,
            "right_middle_proximal_joint": 0.0,
            "right_middle_distal_joint": 0.0,
            "right_ring_proximal_joint": 0.0,
            "right_ring_distal_joint": 0.0,
            "right_pinky_proximal_joint": 0.0,
            "right_pinky_distal_joint": 0.0,
        },
    ),
    actuators={
        "arm_shoulder": ImplicitActuatorCfg(
            joint_names_expr=["arm_joint[1-4]"],
            effort_limit_sim=87.0,
            velocity_limit_sim=2.175,
            stiffness=80.0,
            damping=4.0,
        ),
        "arm_forearm": ImplicitActuatorCfg(
            joint_names_expr=["arm_joint[5-7]"],
            effort_limit_sim=12.0,
            velocity_limit_sim=2.61,
            stiffness=80.0,
            damping=4.0,
        ),
        "revo2_hand": ImplicitActuatorCfg(
            joint_names_expr=[
                "right_thumb_metacarpal_joint",
                "right_thumb_proximal_joint",
                "right_thumb_distal_joint",
                "right_index_proximal_joint",
                "right_index_distal_joint",
                "right_middle_proximal_joint",
                "right_middle_distal_joint",
                "right_ring_proximal_joint",
                "right_ring_distal_joint",
                "right_pinky_proximal_joint",
                "right_pinky_distal_joint",
            ],
            effort_limit_sim=10.0,
            velocity_limit_sim=8.48,
            stiffness=3.0,
            damping=0.1,
            friction=0.01,
        ),
    },
    soft_joint_pos_limit_factor=1.0,
)
"""Configuration for the Revoarm Revo2 right arm and hand."""

REVO2_CFG = REVOARM_REVO2_RIGHT_CFG
"""Alias used by the DexSuite Revo2 lift configuration."""

REVOARM_REVO3_RIGHT_HAND_CFG = articulation_cfg(
    "revoarm_revo3_right_hand.usd",
    {
        "arm": ARM_ACTUATOR,
        "hand": HAND_ACTUATOR,
    },
)
"""Configuration for the Revoarm Revo3 right arm and dexterous hand."""

REVOARM_REVO3_RIGHT_HAND1_CFG = articulation_cfg(
    "revoarm_revo3_right_hand1.usd",
    {
        "arm": ARM_ACTUATOR,
        "hand": HAND_ACTUATOR,
    },
)
"""Configuration for the alternate Revoarm Revo3 right arm and hand USD."""

REVOARM2_OPENARM_CFG = articulation_cfg(
    "revoarm2openarm.usd",
    {
        "joints": ALL_JOINTS_ACTUATOR,
    },
)
"""Configuration for the Revoarm2 OpenArm USD."""
