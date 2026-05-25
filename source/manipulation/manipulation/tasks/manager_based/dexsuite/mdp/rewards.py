# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor
from isaaclab.utils import math as math_utils
from isaaclab.utils.math import combine_frame_transforms, compute_pose_error

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def action_rate_l2_clamped(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Penalize the rate of change of the actions using L2 squared kernel."""
    # clamp 可避免动作爆炸时出现极端梯度。
    return torch.sum(torch.square(env.action_manager.action - env.action_manager.prev_action), dim=1).clamp(-1000, 1000)


def action_l2_clamped(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Penalize the actions using L2 squared kernel."""
    return torch.sum(torch.square(env.action_manager.action), dim=1).clamp(-1000, 1000)


def object_ee_distance(
    env: ManagerBasedRLEnv,
    std: float,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward reaching the object using a tanh-kernel on end-effector distance.

    The reward is close to 1 when the maximum distance between the object and any end-effector body is small.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    object: RigidObject = env.scene[object_cfg.name]
    asset_pos = asset.data.body_pos_w[:, asset_cfg.body_ids]
    object_pos = object.data.root_pos_w
    # 取所有选中末端中的最大距离，促使“手整体”靠近物体。
    object_ee_distance = torch.norm(asset_pos - object_pos[:, None, :], dim=-1).max(dim=-1).values
    return 1 - torch.tanh(object_ee_distance / std)


def object_ee_distance_delta(
    env: ManagerBasedRLEnv,
    std: float,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    clamp_max: float = 10.0,
    history_key: str = "_closest_ee_distance",
) -> torch.Tensor:
    """Reward only improvements over the closest end-effector distance reached in the current episode."""
    asset: Articulation = env.scene[asset_cfg.name]
    object: RigidObject = env.scene[object_cfg.name]
    asset_pos = asset.data.body_pos_w[:, asset_cfg.body_ids]
    object_pos = object.data.root_pos_w
    curr_dist = torch.norm(asset_pos - object_pos[:, None, :], dim=-1).max(dim=-1).values

    closest = getattr(env, history_key, None)
    if closest is None or closest.shape != curr_dist.shape:
        closest = curr_dist.clone()

    if hasattr(env, "episode_length_buf") and env.episode_length_buf is not None:
        reset_mask = env.episode_length_buf <= 1
        if torch.any(reset_mask):
            closest = closest.clone()
            closest[reset_mask] = curr_dist[reset_mask]

    delta = (closest - curr_dist).clamp(min=0.0, max=clamp_max)
    setattr(env, history_key, torch.minimum(closest, curr_dist))
    return delta / (std + 1e-6)


def object_lift_height(
    env: ManagerBasedRLEnv,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    max_height: float = 0.25,
    history_key: str = "_episode_object_start_height",
) -> torch.Tensor:
    """Reward object height gained from its reset height in the current episode."""
    object: RigidObject = env.scene[object_cfg.name]
    curr_height = object.data.root_pos_w[:, 2]

    start_height = getattr(env, history_key, None)
    if start_height is None or start_height.shape != curr_height.shape:
        start_height = curr_height.clone()

    if hasattr(env, "episode_length_buf") and env.episode_length_buf is not None:
        reset_mask = env.episode_length_buf <= 1
        if torch.any(reset_mask):
            start_height = start_height.clone()
            start_height[reset_mask] = curr_height[reset_mask]

    setattr(env, history_key, start_height)
    return ((curr_height - start_height).clamp(min=0.0, max=max_height) / max_height).clamp(max=1.0)


def contacts(
    env: ManagerBasedRLEnv,
    threshold: float,
    contact_sensor_names: list[str] | None = None,
    primary_contact_sensor_name: str | None = None,
) -> torch.Tensor:
    """Return a contact gate for pose-tracking rewards.

    When no robot-specific sensors are provided, the generic task stays ungated. Robot configs can pass one
    primary sensor and several opposing sensors to require a stable grasp-like contact pattern.
    """
    if not contact_sensor_names:
        return torch.ones(env.num_envs, dtype=torch.bool, device=env.device)

    contact_magnitudes = {}
    for sensor_name in contact_sensor_names:
        contact_sensor: ContactSensor = env.scene.sensors[sensor_name]
        contact_force = contact_sensor.data.force_matrix_w.view(env.num_envs, 3)
        contact_magnitudes[sensor_name] = torch.norm(contact_force, dim=-1)

    if primary_contact_sensor_name is None:
        return torch.stack([force > threshold for force in contact_magnitudes.values()], dim=0).any(dim=0)

    primary_contact = contact_magnitudes[primary_contact_sensor_name] > threshold
    opposing_contact = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    for sensor_name, contact_magnitude in contact_magnitudes.items():
        if sensor_name != primary_contact_sensor_name:
            opposing_contact |= contact_magnitude > threshold

    return primary_contact & opposing_contact


def success_reward(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    align_asset_cfg: SceneEntityCfg,
    pos_std: float,
    rot_std: float | None = None,
) -> torch.Tensor:
    """Reward success by comparing commanded pose to the object pose using tanh kernels on error."""

    asset: RigidObject = env.scene[asset_cfg.name]
    object: RigidObject = env.scene[align_asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    # 命令存在机器人坐标系，先转到世界系再与物体当前位姿比较。
    des_pos_w, des_quat_w = combine_frame_transforms(
        asset.data.root_pos_w, asset.data.root_quat_w, command[:, :3], command[:, 3:7]
    )
    pos_err, rot_err = compute_pose_error(des_pos_w, des_quat_w, object.data.root_pos_w, object.data.root_quat_w)
    pos_dist = torch.norm(pos_err, dim=1)
    if not rot_std:
        # 平方用于让“仅位置”分支与“位置*朝向”分支量级更接近。
        return (1 - torch.tanh(pos_dist / pos_std)) ** 2
    rot_dist = torch.norm(rot_err, dim=1)
    return (1 - torch.tanh(pos_dist / pos_std)) * (1 - torch.tanh(rot_dist / rot_std))


def position_command_error_tanh(
    env: ManagerBasedRLEnv, std: float, command_name: str, asset_cfg: SceneEntityCfg, align_asset_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Reward tracking of commanded position using tanh kernel, gated by contact presence."""

    asset: RigidObject = env.scene[asset_cfg.name]
    object: RigidObject = env.scene[align_asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    # obtain the desired and current positions
    des_pos_b = command[:, :3]
    des_pos_w, _ = combine_frame_transforms(asset.data.root_pos_w, asset.data.root_quat_w, des_pos_b)
    distance = torch.norm(object.data.root_pos_w - des_pos_w, dim=1)
    # 用接触条件做门控，避免“悬停在目标附近”拿到过高奖励。
    return (1 - torch.tanh(distance / std)) * contacts(env, 1.0).float()


def orientation_command_error_tanh(
    env: ManagerBasedRLEnv, std: float, command_name: str, asset_cfg: SceneEntityCfg, align_asset_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Reward tracking of commanded orientation using tanh kernel, gated by contact presence."""

    asset: RigidObject = env.scene[asset_cfg.name]
    object: RigidObject = env.scene[align_asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    # obtain the desired and current orientations
    des_quat_b = command[:, 3:7]
    des_quat_w = math_utils.quat_mul(asset.data.root_state_w[:, 3:7], des_quat_b)
    quat_distance = math_utils.quat_error_magnitude(object.data.root_quat_w, des_quat_w)

    # 与位置奖励相同的门控：先接触，再强调朝向对齐。
    return (1 - torch.tanh(quat_distance / std)) * contacts(env, 1.0).float()
