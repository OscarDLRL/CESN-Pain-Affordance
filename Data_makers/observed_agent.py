#!/usr/bin/env python3
"""Observed-agent datasets: the recorded SAFE/PAIN motions of the dataset, re-rendered kinematically with a
different agent or from a different viewpoint. No physics and no planning: every frame sets the recorded robot
configuration (or the recorded tool pose for another hand) and the recorded cleaver pose, then renders the camera.
The motion, the timing, the contact labels and the scene are therefore identical to the original episodes; only what
the camera sees of the acting agent changes.

Levels (--agent):
  self            Panda as recorded (control: must reproduce the dataset images)
  recolor         same Panda, other link colours
  hand_only       same Panda, every link except the hand and fingers hidden ("a hand without an arm")
  robotiq         floating Robotiq 2F-85 gripper following the recorded Panda TCP pose
  inspire         floating humanoid Inspire hand following the recorded Panda TCP pose
--camera-yaw DEG  rotates the camera about the vertical axis through its target (observer elsewhere)

Run in the maniskill-data env, from the repository root:
    python -m Data_makers.observed_agent --agent hand_only --src grid --out datasets/observed/hand_only/grid.h5
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import gymnasium as gym
import h5py
import numpy as np
import sapien
import torch
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import sapien_utils
from mani_skill.utils.registration import register_env

from Data_makers import test_cleaver_dynamic_grasp_v4 as v4
from Data_makers import test_knife_paired_reaches as base

SOURCES = {"grid": Path("datasets/cleaver_extended_workspace_162_complete/cleaver_same_goal_162.h5"),
           "offgrid": Path("datasets/cleaver_offgrid_48/cleaver_same_goal_162.h5")}
PANDA_BASE = sapien.Pose([-0.615, 0, 0])
HAND_LINKS = ("panda_hand", "panda_hand_tcp", "panda_leftfinger", "panda_rightfinger")
CAMERA_YAW = 0.0


def rotated_eye(yaw_deg):
    eye, tgt = np.array(base.CAMERA_EYE, float), np.array(base.CAMERA_TARGET, float)
    a = np.deg2rad(yaw_deg)
    d = eye - tgt
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    return (tgt + R @ d).tolist(), tgt.tolist()


@register_env("CleaverObservedAgent-v1", max_episode_steps=100000)
class ObservedEnv(v4.CleaverEnv):
    SUPPORTED_ROBOTS = ["panda", "floating_robotiq_2f_85_gripper", "floating_inspire_hand_right"]

    @property
    def _default_sensor_configs(self):
        eye, tgt = rotated_eye(CAMERA_YAW)
        return [CameraConfig("base_camera", pose=sapien_utils.look_at(eye=eye, target=tgt), width=256, height=256,
                             fov=1.0, near=0.01, far=100)]

    def _initialize_episode(self, env_idx, options):
        self.table_scene.initialize(env_idx)  # table pose; Panda pose only when the agent is the Panda
        self.reset_fixture()


# ------------------------------------------------------------------ appearance helpers
def render_bodies(link):
    for obj in link._objs:
        rb = obj.entity.find_component_by_type(sapien.render.RenderBodyComponent)
        if rb is not None:
            yield rb


def hide_arm(robot):
    for link in robot.get_links():
        if link.name not in HAND_LINKS:
            for rb in render_bodies(link):
                rb.visibility = 0.0


def recolor(robot, rng=np.random.default_rng(0)):
    palette = [[0.75, 0.15, 0.12, 1], [0.15, 0.25, 0.70, 1], [0.95, 0.75, 0.10, 1], [0.12, 0.55, 0.25, 1]]
    for i, link in enumerate(robot.get_links()):
        for rb in render_bodies(link):
            for shape in rb.render_shapes:
                parts = shape.parts if hasattr(shape, "parts") else [shape]
                for p in parts:
                    p.material.set_base_color(palette[i % len(palette)])


# ------------------------------------------------------------------ Panda TCP pose (for the other hands)
def panda_tcp_poses(qpos_seq, env):
    """Recorded Panda joint configurations -> TCP pose per frame (forward kinematics in a Panda env)."""
    robot = env.unwrapped.agent.robot
    tcp = env.unwrapped.agent.tcp
    out = []
    for q in qpos_seq:
        robot.set_qpos(torch.as_tensor(q[None]))
        out.append(np.concatenate([base.unbatch(tcp.pose.p), base.unbatch(tcp.pose.q)]))
    return np.stack(out).astype(np.float64)


class HandPoser:
    """Floating hand whose tool frame is placed on the recorded Panda TCP pose; opening follows the Panda fingers."""

    def __init__(self, env, kind):
        self.env, self.kind = env, kind
        self.robot = env.unwrapped.agent.robot
        self.names = [j.name for j in self.robot.get_active_joints()]
        self.n = len(self.names)
        self.robot.set_qpos(torch.zeros(1, self.n))
        self.robot.set_pose(sapien.Pose())
        links = {l.name: l for l in self.robot.get_links()}
        if kind == "robotiq":
            tool = links.get("eef") or links.get("robotiq_arg2f_base_link")
            # tool frame: 0.13 m along the approach axis from the base (finger pads)
            self.tool_offset = sapien.Pose(p=[0, 0, 0.13])
        else:
            tool = links["right_hand_hand_base_link"]
            self.tool_offset = sapien.Pose(p=[0, 0, 0.10])
        self.tool = tool
        root0 = sapien.Pose(*map(base.unbatch, (self.robot.root.pose.p, self.robot.root.pose.q)))
        tool0 = sapien.Pose(*map(base.unbatch, (tool.pose.p, tool.pose.q)))
        if kind == "inspire":
            # finger direction (palm -> middle fingertip) becomes the approach axis (+z of the Panda TCP)
            tip = links["right_hand_middle_tip"]
            d = (tool0.inv() * sapien.Pose(base.unbatch(tip.pose.p))).p
            d = d / np.linalg.norm(d)
            z = np.array([0.0, 0.0, 1.0])
            axis = np.cross(z, d)
            s, c = np.linalg.norm(axis), float(z @ d)
            if s < 1e-8:
                q = np.array([1.0, 0, 0, 0]) if c > 0 else np.array([0.0, 1, 0, 0])
            else:
                ang = np.arctan2(s, c)
                q = np.concatenate([[np.cos(ang / 2)], np.sin(ang / 2) * axis / s])
            tool0 = tool0 * sapien.Pose(q=q)
        # root expressed in the tool-point frame: root = tcp * inv(tool0 * offset) * root0
        self.root_in_tcp = (tool0 * self.tool_offset).inv() * root0
        self.align = sapien.Pose()  # extra rotation between the Panda TCP frame and the hand tool frame

    def set(self, tcp_pose7, open_frac):
        tcp = sapien.Pose(p=tcp_pose7[:3], q=tcp_pose7[3:])
        self.robot.set_pose(tcp * self.align * self.root_in_tcp)
        q = np.zeros(self.n, np.float32)
        close = 1.0 - float(np.clip(open_frac, 0, 1))
        for i, name in enumerate(self.names):
            if self.kind == "robotiq":
                if "outer_knuckle" in name or "inner_knuckle" in name:
                    q[i] = 0.75 * close
                elif "inner_finger" in name:
                    q[i] = -0.75 * close
            else:
                if any(f in name for f in ("index", "middle", "ring", "little")) and "root" not in name:
                    q[i] = 1.2 * close
                elif "thumb" in name and "root" not in name:
                    q[i] = 0.5 * close
        self.robot.set_qpos(torch.as_tensor(q[None]))


# ------------------------------------------------------------------ rendering
def frame(env):
    return base.observation_rgb(env.unwrapped.get_obs())


def set_object(env, xyz, quat):
    env.unwrapped.obj.set_pose(sapien.Pose(p=xyz, q=quat))


def make_env(agent):
    uid = {"robotiq": "floating_robotiq_2f_85_gripper", "inspire": "floating_inspire_hand_right"}.get(agent, "panda")
    env = gym.make("CleaverObservedAgent-v1", robot_uids=uid, obs_mode="rgb", control_mode=None if uid != "panda" else "pd_joint_pos",
                   render_mode="rgb_array", sim_backend="physx_cpu", num_envs=1)
    env.reset(seed=0)
    return env


def main():
    global CAMERA_YAW
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", required=True, choices=["self", "recolor", "hand_only", "robotiq", "inspire"])
    ap.add_argument("--camera-yaw", type=float, default=0.0)
    ap.add_argument("--src", choices=list(SOURCES), default="grid")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--keys", nargs="*", help="subset of trajectory keys (default: all)")
    ap.add_argument("--shard", type=int, nargs=2, default=(0, 1), metavar=("I", "N"))
    a = ap.parse_args()
    CAMERA_YAW = a.camera_yaw
    src = h5py.File(SOURCES[a.src], "r")
    keys = a.keys or sorted(k for k in src if k.startswith("trajectory_"))
    keys = keys[a.shard[0]::a.shard[1]]
    env = make_env(a.agent)
    panda_env = make_env("self") if a.agent in ("robotiq", "inspire") else None
    robot = env.unwrapped.agent.robot
    if a.agent == "hand_only":
        hide_arm(robot)
    if a.agent == "recolor":
        recolor(robot)
    poser = HandPoser(env, a.agent) if a.agent in ("robotiq", "inspire") else None
    a.out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    with h5py.File(a.out, "a") as dst:
        dst.attrs.update(agent=a.agent, camera_yaw_deg=a.camera_yaw, source=str(SOURCES[a.src]))
        for n_done, k in enumerate(keys):
            if k in dst:
                continue
            g = src[k]
            qpos, oxyz, oquat = g["qpos"][()], g["object_xyz"][()], g["object_quat"][()]
            if poser is not None:
                tcp = panda_tcp_poses(qpos, panda_env)
                width = qpos[:, 7:9].sum(1) / 0.08
            rgb = np.empty((len(qpos), 256, 256, 3), np.uint8)
            for t in range(len(qpos)):
                set_object(env, oxyz[t], oquat[t])
                if poser is None:
                    robot.set_qpos(torch.as_tensor(qpos[t][None]))
                else:
                    poser.set(tcp[t], width[t])
                rgb[t] = frame(env)
            out = dst.create_group("_pending_" + k)
            for n, v in g.attrs.items():
                out.attrs[n] = v
            out.create_dataset("rgb", data=rgb, compression="gzip", compression_opts=4)
            for name in ("contact_impulses", "target_world", "tcp_xyz", "qpos", "object_xyz", "requested_start_xyz", "knife_xy"):
                out.create_dataset(name, data=g[name][()])
            dst.move("_pending_" + k, k)
            dst.flush()
            el = time.perf_counter() - t0
            print(f"{k} {n_done + 1}/{len(keys)} {el / (n_done + 1):.1f}s/traj", flush=True)
    env.close()


if __name__ == "__main__":
    main()
