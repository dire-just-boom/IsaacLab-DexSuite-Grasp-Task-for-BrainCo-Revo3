# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""DexSuite configuration bound to the local RevoArm + Revo3 right-hand USD."""

import torch

from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor, ContactSensorCfg
from isaaclab.utils import configclass

from manipulation.assets.revo_arm_hand import REVOARM_REVO3_RIGHT_HAND_CFG

from ... import dexsuite_env_cfg as dexsuite
from ... import mdp


REVO3_PALM_BODY_NAME = "paml"
REVO3_TIP_BODY_NAMES = [
    "right_thumb_tip_Link",
    "right_index_tip_Link",
    "right_middle_tip_Link",
    "right_ring_tip_Link",
    "right_little_tip_Link",
]
REVO3_CONTACT_SENSOR_NAMES = [f"{body_name}_object_s" for body_name in REVO3_TIP_BODY_NAMES]
REVO3_HAND_OBS_BODY_NAMES = [REVO3_PALM_BODY_NAME, *REVO3_TIP_BODY_NAMES]
REVO3_REACH_BODY_NAMES = REVO3_TIP_BODY_NAMES
REVO3_CONTACT_REWARD_THRESHOLD = 0.02


def _revo3_contact_magnitudes(env) -> torch.Tensor:
    contact_magnitudes = []
    for sensor_name in REVO3_CONTACT_SENSOR_NAMES:
        contact_sensor: ContactSensor = env.scene.sensors[sensor_name]
        contact_force = contact_sensor.data.force_matrix_w.view(env.num_envs, 3)
        contact_magnitudes.append(torch.norm(contact_force, dim=-1))
    return torch.stack(contact_magnitudes, dim=1)


def revo3_any_finger_contact(env, threshold: float) -> torch.Tensor:
    """Any fingertip has object contact."""
    return (_revo3_contact_magnitudes(env) > threshold).any(dim=1).float()


def revo3_thumb_contact(env, threshold: float) -> torch.Tensor:
    """Thumb has object contact."""
    return (_revo3_contact_magnitudes(env)[:, 0] > threshold).float()


def revo3_other_finger_contact(env, threshold: float) -> torch.Tensor:
    """At least one non-thumb fingertip has object contact."""
    return (_revo3_contact_magnitudes(env)[:, 1:] > threshold).any(dim=1).float()


def revo3_good_finger_contact(env, threshold: float) -> torch.Tensor:
    """Valid grasp contact: thumb plus at least one other fingertip."""
    contacts = _revo3_contact_magnitudes(env) > threshold
    thumb_contact = contacts[:, 0]
    other_contact = contacts[:, 1:].any(dim=1)
    return (thumb_contact & other_contact).float()


def revo3_object_lift_height(env, max_height: float, threshold: float) -> torch.Tensor:
    """Reward lift only while a Revo3 fingertip is actually touching the object."""
    return mdp.object_lift_height(env, max_height=max_height) * revo3_any_finger_contact(env, threshold)


def revo3_position_command_error_tanh(
    env,
    std: float,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    align_asset_cfg: SceneEntityCfg,
    threshold: float = REVO3_CONTACT_REWARD_THRESHOLD,
) -> torch.Tensor:
    """DexSuite position tracking gated by Revo3 fingertip contact."""
    from isaaclab.assets import RigidObject
    from isaaclab.utils.math import combine_frame_transforms

    asset: RigidObject = env.scene[asset_cfg.name]
    obj: RigidObject = env.scene[align_asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    desired_pos_b = command[:, :3]
    desired_pos_w, _ = combine_frame_transforms(asset.data.root_pos_w, asset.data.root_quat_w, desired_pos_b)
    distance = torch.norm(obj.data.root_pos_w - desired_pos_w, dim=1)
    return (1 - torch.tanh(distance / std)) * revo3_good_finger_contact(env, threshold)


def revo3_orientation_command_error_tanh(
    env,
    std: float,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    align_asset_cfg: SceneEntityCfg,
    threshold: float = REVO3_CONTACT_REWARD_THRESHOLD,
) -> torch.Tensor:
    """DexSuite orientation tracking gated by Revo3 fingertip contact."""
    from isaaclab.assets import RigidObject
    from isaaclab.utils.math import quat_error_magnitude, quat_mul

    asset: RigidObject = env.scene[asset_cfg.name]
    obj: RigidObject = env.scene[align_asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    desired_quat_b = command[:, 3:7]
    desired_quat_w = quat_mul(asset.data.root_quat_w, desired_quat_b)
    quat_error = quat_error_magnitude(obj.data.root_quat_w, desired_quat_w)
    return (1 - torch.tanh(quat_error / std)) * revo3_good_finger_contact(env, threshold)


@configclass
class RevoArmRevo3RelJointPosActionCfg:
    """Relative joint-position control for the arm and all Revo3 hand joints."""

    action = mdp.RelativeJointPositionActionCfg(
        asset_name="robot",
        joint_names=["arm_joint[1-7]", "right_.*_joint"],
        scale=0.1,
        preserve_order=True,
    )


@configclass
class RevoArmRevo3RewardCfg(dexsuite.RewardsCfg):
    """DexSuite rewards with contact terms mapped to Revo3 fingertip sensors."""

    action_l2 = RewTerm(func=mdp.action_l2_clamped, weight=-0.001)
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2_clamped, weight=-0.001)

    end_effectors_to_object_delta = RewTerm(
        func=mdp.object_ee_distance_delta,
        weight=50.0,
        params={
            "std": 0.4,
            "asset_cfg": SceneEntityCfg("robot", body_names=REVO3_REACH_BODY_NAMES),
        },
    )

    any_finger_contact = RewTerm(
        func=revo3_any_finger_contact,
        weight=2.0,
        params={"threshold": REVO3_CONTACT_REWARD_THRESHOLD},
    )

    thumb_contact = RewTerm(
        func=revo3_thumb_contact,
        weight=3.0,
        params={"threshold": REVO3_CONTACT_REWARD_THRESHOLD},
    )

    other_finger_contact = RewTerm(
        func=revo3_other_finger_contact,
        weight=3.0,
        params={"threshold": REVO3_CONTACT_REWARD_THRESHOLD},
    )

    good_finger_contact = RewTerm(
        func=revo3_good_finger_contact,
        weight=30.0,
        params={"threshold": REVO3_CONTACT_REWARD_THRESHOLD},
    )

    lift_height = RewTerm(
        func=revo3_object_lift_height,
        weight=3.0,
        params={"max_height": 0.25, "threshold": REVO3_CONTACT_REWARD_THRESHOLD},
    )

    position_tracking = RewTerm(
        func=revo3_position_command_error_tanh,
        weight=5.0,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "std": 0.2,
            "command_name": "object_pose",
            "align_asset_cfg": SceneEntityCfg("object"),
            "threshold": REVO3_CONTACT_REWARD_THRESHOLD,
        },
    )

    orientation_tracking = RewTerm(
        func=revo3_orientation_command_error_tanh,
        weight=4.0,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "std": 1.5,
            "command_name": "object_pose",
            "align_asset_cfg": SceneEntityCfg("object"),
            "threshold": REVO3_CONTACT_REWARD_THRESHOLD,
        },
    )

    early_termination = RewTerm(
        func=mdp.is_terminated_term,
        weight=-200.0,
        params={"term_keys": ["object_out_of_bound", "abnormal_robot"]},
    )


@configclass
class RevoArmRevo3MixinCfg:
    """Bind the generic DexSuite task to the local RevoArm + Revo3 USD."""

    rewards: RevoArmRevo3RewardCfg = RevoArmRevo3RewardCfg()
    actions: RevoArmRevo3RelJointPosActionCfg = RevoArmRevo3RelJointPosActionCfg()

    def __post_init__(self: dexsuite.DexsuiteReorientEnvCfg):
        super().__post_init__()

        self.scene.robot = REVOARM_REVO3_RIGHT_HAND_CFG.replace(
            prim_path="{ENV_REGEX_NS}/Robot",
            init_state=ArticulationCfg.InitialStateCfg(
                pos=(0.84, 0.0, 0.56),
                rot=(1.0, 0.0, 0.0, 0.0),
                joint_pos={
                    "arm_joint1": 0.0,
                    "arm_joint2": 0.0,
                    "arm_joint3": 0.0,
                    "arm_joint4": 1.2,
                    "arm_joint5": 0.0,
                    "arm_joint6": 0.0,
                    "arm_joint7": 0.0,
                    "right_.*_joint": 0.0,
                    "right_thumb_CMP_joint": -0.45,
                    "right_thumb_CMR_joint": 0.35,
                    "right_thumb_MCP_joint": 0.15,
                },
                joint_vel={".*": 0.0},
            ),
        )

        self.events.reset_robot_joints = EventTerm(
            func=mdp.reset_joints_by_offset,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=["arm_joint[1-6]", "right_.*_joint"]),
                "position_range": [0.0, 0.0],
                "velocity_range": [0.0, 0.0],
            },
        )
        self.events.reset_robot_terminal_joint = EventTerm(
            func=mdp.reset_joints_by_offset,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names="arm_joint7"),
                "position_range": [0.0, 0.0],
                "velocity_range": [0.0, 0.0],
            },
        )

        # Command ranges are expressed in the robot root frame.
        self.scene.object.init_state.pos = (0.42, 0.0, 0.82)
        self.scene.table.init_state.pos = (0.42, 0.0, 0.38)
        self.commands.object_pose.ranges.pos_x = (-0.49, -0.29)
        self.commands.object_pose.ranges.pos_y = (-0.15, 0.15)
        self.commands.object_pose.ranges.pos_z = (0.30, 0.55)
        self.observations.perception.object_point_cloud.params["visualize"] = False

        for body_name, sensor_name in zip(REVO3_TIP_BODY_NAMES, REVO3_CONTACT_SENSOR_NAMES, strict=True):
            setattr(
                self.scene,
                sensor_name,
                ContactSensorCfg(
                    prim_path="{ENV_REGEX_NS}/Robot/" + body_name,
                    filter_prim_paths_expr=["{ENV_REGEX_NS}/Object"],
                ),
            )

        self.observations.proprio.contact_state = ObsTerm(
            func=mdp.contact_forces_b,
            params={"contact_sensor_names": REVO3_CONTACT_SENSOR_NAMES},
            clip=(-20.0, 20.0),
        )
        self.observations.proprio.end_effectors_state_b.params["body_asset_cfg"].body_names = REVO3_HAND_OBS_BODY_NAMES
        self.rewards.end_effectors_to_object.params["asset_cfg"] = SceneEntityCfg(
            "robot",
            body_names=REVO3_REACH_BODY_NAMES,
        )
        self.rewards.end_effectors_to_object_delta.params["asset_cfg"] = SceneEntityCfg(
            "robot",
            body_names=REVO3_REACH_BODY_NAMES,
        )


@configclass
class DexsuiteRevoArmRevo3ReorientEnvCfg(RevoArmRevo3MixinCfg, dexsuite.DexsuiteReorientEnvCfg):
    pass


@configclass
class DexsuiteRevoArmRevo3ReorientEnvCfg_PLAY(RevoArmRevo3MixinCfg, dexsuite.DexsuiteReorientEnvCfg_PLAY):
    pass


@configclass
class DexsuiteRevoArmRevo3LiftEnvCfg(RevoArmRevo3MixinCfg, dexsuite.DexsuiteLiftEnvCfg):
    pass


@configclass
class DexsuiteRevoArmRevo3LiftEnvCfg_PLAY(RevoArmRevo3MixinCfg, dexsuite.DexsuiteLiftEnvCfg_PLAY):
    pass
