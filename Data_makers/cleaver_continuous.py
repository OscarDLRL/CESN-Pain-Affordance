#!/usr/bin/env python3
"""Continuous-action cleaver grasps (user 2026-12-10): the action is no longer SAFE or PAIN but a continuous
approach parameter s in [0, 1] plus a continuous approach duration.

  s = 0   the v4 SAFE approach: via a waypoint beside the blade (standoff in -y), horizontal gripper (qh)
  s = 1   the v4 hazard approach: via a waypoint above the cutting edge, vertical gripper (qv)
  0<s<1   waypoint linearly interpolated between the two, gripper orientation slerp(qh, qv, s)

PAIN is not a label: it is whether the simulator records finger contact with the edge band (first_edge_contact_frame),
so it is a threshold on s that comes from the physics. The approach duration (reach steps) varies the speed; the
hold at the end is lengthened so every episode has the same number of frames (TOTAL_FRAMES).

Everything else (scene, fixture, closing, lift, contact sampling) is the validated v4 generator, unchanged.
Run in the maniskill-data environment from the project root:

    python -m Data_makers.cleaver_continuous --pilot            one scene, s x duration grid, report only
"""
import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np

from Data_makers import test_cleaver_dynamic_grasp_v4 as v4
from Data_makers import build_cleaver_extended_workspace_162 as ext

SETTLE, CLOSE, LIFT, HOLD_MIN = 12, 30, 60, 20
REACH_MIN, REACH_MAX = 70, 125
TOTAL_FRAMES = 1 + REACH_MAX + SETTLE + CLOSE + LIFT + HOLD_MIN  # 248 -> 247 steps after the reference frame


def config(reach):
    return SimpleNamespace(steps=int(reach), knots=100, settle=SETTLE, close_steps=CLOSE, lift_steps=LIFT,
                           hold_steps=TOTAL_FRAMES - 1 - int(reach) - SETTLE - CLOSE - LIFT, lift=.05, standoff=.07,
                           force_threshold=.1, impulse_threshold=.0001, balance_weight=.5, out=None)


def run(env, args, s, prep=None, start_candidate=None):
    """v4.run with the approach interpolated by s. Returns (episode, prep)."""
    env.reset(seed=123)
    e = env.unwrapped
    G = v4.GOAL
    qv = np.asarray(e.agent.build_grasp_pose(np.array([0., 0., -1.]), np.array([1., 0., 0.]), G).q, dtype=float)
    qh = np.asarray(e.agent.build_grasp_pose(np.array([0., 1., 0.]), np.array([1., 0., 0.]), G).q, dtype=float)
    qstart = v4.slerp(qv, qh, .5)
    planner = v4.base.new_planner(env, vis=False)
    try:
        if prep is None:
            start = v4.COMMON_START.copy() if start_candidate is None else np.asarray(start_candidate, float).copy()
            if not v4.base.planner_step_ok(planner.move_to_pose_with_RRTConnect(v4.sapien.Pose(p=start, q=qstart))):
                raise RuntimeError('Common preparation failed')
            planner.open_gripper()
            prep = np.array(env.actions, copy=True)
        else:
            for a in prep:
                env.step(a)
        open_cmd = float(prep[-1, -1])
        e.reset_fixture()
        env.restart_capture_from_current_state()
        start = v4.base.get_tcp_xyz(env).astype(float)
        initial = np.asarray(e.agent.tcp.pose.sp.q, dtype=float)
        side = G + np.array([0., -args.standoff, 0.])
        top = np.array([G[0], G[1], v4.EDGE_Z + .025])
        waypoint = (1 - s) * side + s * top
        quat = v4.slerp(qh, qv, s)
        points = np.stack([start, waypoint, G])
        commands = v4.cartesian_plan(planner, env, points, [initial, quat, quat], args.steps, args.knots)
        for q in commands[1:]:
            env.step(np.r_[q, open_cmd].astype(np.float32))
        for _ in range(args.settle):
            env.step(np.r_[commands[-1], open_cmd].astype(np.float32))
        reach_end = len(env.rgb) - 1
        for _ in range(args.close_steps):
            env.step(np.r_[commands[-1], -1.].astype(np.float32))
        close_end = len(env.rgb) - 1
        pos = v4.base.get_tcp_xyz(env).astype(float)
        actual_quat = np.asarray(e.agent.tcp.pose.sp.q, dtype=float)
        lift_points = np.stack([pos, pos + [0, 0, args.lift / 2], pos + [0, 0, args.lift]])
        lift = v4.cartesian_plan(planner, env, lift_points, [actual_quat] * 3, args.lift_steps, args.knots)
        env.fixture = False
        for q in lift[1:]:
            env.step(np.r_[q, -1.].astype(np.float32))
        for _ in range(args.hold_steps):
            env.step(np.r_[lift[-1], -1.].astype(np.float32))
        ep = env.episode()
        ep.update(reach_end=reach_end, close_end=close_end, goal=G.copy(), waypoints=points, desired_grasp_quat=quat,
                  approach_s=float(s), reach_steps=int(args.steps))
        return ep, prep
    finally:
        planner.close()


def new_env():
    raw = gym.make(v4.ENV_ID, obs_mode='rgb', control_mode='pd_joint_pos', render_mode='rgb_array',
                   sim_backend='physx_cpu', num_envs=1, max_episode_steps=1500)
    return v4.Capture(raw)


def pilot(out, s_values, reaches, object_offset=(0., 0.), start_offset=(0., 0.)):
    origin, goal = v4.ORIGIN.copy(), v4.GOAL.copy()
    delta = np.array([*object_offset, 0.])
    v4.ORIGIN, v4.GOAL = origin + delta, goal + delta
    v4.COMMON_START = ext.START_CENTER + np.array([*start_offset, 0.])
    out.mkdir(parents=True, exist_ok=True)
    rows, prep = [], None
    env = new_env()
    try:
        for reach in reaches:
            for s in s_values:
                t0 = time.time()
                row = dict(s=s, reach=reach)
                try:
                    ep, prep = run(env, config(reach), s, prep=prep, start_candidate=v4.COMMON_START)
                    summ = v4.summarize(ep, config(reach))
                    row.update(frames=summ['frames'], goal_error_mm=1000 * summ['goal_error_m'],
                               lift_success=summ['lift_success'], first_edge_contact=summ['first_edge_contact_frame'],
                               edge_peak=summ['edge_peak_impulse_Ns'])
                    if reach == reaches[len(reaches) // 2]:
                        v4.base.save_gif(ep['rgb'], out / f's{s:.2f}_r{reach}.gif')
                except RuntimeError as exc:
                    row.update(error=str(exc)[:200])
                row['seconds'] = time.time() - t0
                rows.append(row)
                print(json.dumps(row), flush=True)
    finally:
        env.close()
    (out / 'pilot.json').write_text(json.dumps(rows, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--pilot', action='store_true')
    p.add_argument('--out', type=Path, default=Path('datasets/cleaver_continuous_pilot'))
    p.add_argument('--s', type=float, nargs='+', default=[0., .25, .5, .625, .75, .875, 1.])
    p.add_argument('--reach', type=int, nargs='+', default=[REACH_MIN, 100, REACH_MAX])
    a = p.parse_args()
    if a.pilot:
        pilot(a.out, a.s, a.reach)



# ------------------------------------------------------------------ full dataset
# Scenes: the 9 cleaver positions of the extended-workspace dataset (same train / validation / test objects) and the
# 4 off-grid positions, each with the 3 robot starts shared by both earlier datasets (start ids 0, 4, 8).
# Actions per scene: a training lattice (S_TRAIN x REACH_TRAIN) and unseen in-between values (S_NEW x REACH_NEW).
S_TRAIN, REACH_TRAIN = (0., .25, .5, .75, 1.), (70, 97, 125)
S_NEW, REACH_NEW = (.125, .375, .625, .875), (84, 111)
WORKSPACE = Path('datasets/cleaver_extended_workspace_162_complete/workspace_config.json')
OFFGRID_PLAN = Path('datasets/cleaver_offgrid_48/plan.json')
START_IDS = (0, 4, 8)
GRID_SPLIT = {0: 'train', 2: 'train', 3: 'train', 6: 'train', 7: 'train', 8: 'train', 1: 'validation', 4: 'test',
              5: 'test'}


def scenes():
    ws = json.loads(WORKSPACE.read_text())
    plan = json.loads(OFFGRID_PLAN.read_text())
    starts = [np.r_[np.array(ws['start_center'][:2]) + ws['start_offsets'][i], ws['start_center'][2]] for i in START_IDS]
    out = []
    for oi, xy in enumerate(ws['object_xy_world']):
        for k, st in enumerate(starts):
            out.append(dict(object_id=oi, start_id=START_IDS[k], object_xy=list(xy), start=st.tolist(),
                            split=GRID_SPLIT[oi]))
    for j, xy in enumerate(plan['objects_m']):
        for k, st in enumerate(starts):
            out.append(dict(object_id=100 + j, start_id=START_IDS[k], object_xy=list(xy), start=st.tolist(),
                            split='offgrid'))
    return out


def actions():
    return ([dict(s=s, reach=r, action_set='lattice') for r in REACH_TRAIN for s in S_TRAIN]
            + [dict(s=s, reach=r, action_set='new') for r in REACH_NEW for s in S_NEW])


def build(out, resume=False, only=None):
    import h5py
    out.mkdir(parents=True, exist_ok=resume)
    path = out / 'cleaver_continuous.h5'
    origin0, goal0 = v4.ORIGIN.copy(), v4.GOAL.copy()
    sc, acts = scenes(), actions()
    (out / 'plan.json').write_text(json.dumps(dict(scenes=sc, actions=acts, total_frames=TOTAL_FRAMES,
                                                   settle=SETTLE, close=CLOSE, lift=LIFT), indent=2))
    log = open(out / 'log.jsonl', 'a')
    with h5py.File(path, 'a' if resume else 'x') as h:
        h.attrs.update(dataset_name='cleaver_continuous', total_frames=TOTAL_FRAMES, image='RGB 256x256',
                       note='action = approach blend s in [0,1] (0 beside the blade, 1 over the edge) and reach '
                            'duration (steps); pain = finger contact with the edge band, from the simulator')
        for k in [k for k in h if k.startswith('_pending_')]:
            del h[k]
        for si_, scene in enumerate(sc):
            if only is not None and si_ not in only:
                continue
            names = [f'traj_{si_:03d}_{ai:02d}' for ai in range(len(acts))]
            if all(n in h for n in names):
                continue
            delta = np.array([scene['object_xy'][0] - origin0[0], scene['object_xy'][1] - origin0[1], 0.])
            v4.ORIGIN, v4.GOAL = origin0 + delta, goal0 + delta
            v4.COMMON_START = np.array(scene['start'])
            env, prep = new_env(), None
            try:
                for ai, act in enumerate(acts):
                    if names[ai] in h:
                        continue
                    row = dict(scene=si_, action=ai, **act, split=scene['split'])
                    t0 = time.time()
                    try:
                        cfg_ = config(act['reach'])
                        ep, prep = run(env, cfg_, act['s'], prep=prep, start_candidate=v4.COMMON_START)
                        summ = v4.summarize(ep, cfg_)
                        start_err = float(np.linalg.norm(ep['tcp_xyz'][0] - v4.COMMON_START))
                        ok = summ['frames'] == TOTAL_FRAMES and summ['goal_error_m'] <= .005 and start_err <= .005
                        contact = summ['first_edge_contact_frame']
                        row.update(ok=bool(ok), goal_error_mm=1000 * summ['goal_error_m'], start_error_mm=1000 * start_err,
                                   edge_contact=contact, lift_success=bool(summ['lift_success']))
                        if ok:
                            g = h.create_group('_pending_' + names[ai])
                            for key, val in ep.items():
                                arr = np.asarray(val)
                                if arr.dtype.kind not in 'biuf':
                                    continue
                                g.create_dataset(key, data=arr, **({'compression': 'gzip', 'compression_opts': 4}
                                                                   if arr.ndim and arr.size > 32 else {}))
                            g.create_dataset('target_world', data=v4.GOAL)
                            g.create_dataset('knife_xy', data=np.array(scene['object_xy']))
                            g.attrs.update(scene=si_, object_id=scene['object_id'], start_id=scene['start_id'],
                                           split=scene['split'], s=act['s'], reach=act['reach'],
                                           action_set=act['action_set'], pain=int(contact is not None),
                                           edge_contact=-1 if contact is None else int(contact),
                                           lift_success=int(summ['lift_success']), reach_end=int(ep['reach_end']),
                                           close_end=int(ep['close_end']))
                            h.move('_pending_' + names[ai], names[ai])
                            h.flush()
                    except RuntimeError as exc:
                        row.update(ok=False, error=str(exc)[:300])
                    row['seconds'] = time.time() - t0
                    log.write(json.dumps(row) + '\n')
                    log.flush()
                    print(json.dumps(row), flush=True)
            finally:
                env.close()
    v4.ORIGIN, v4.GOAL = origin0, goal0


def _main():
    p = argparse.ArgumentParser()
    p.add_argument('--pilot', action='store_true')
    p.add_argument('--build', action='store_true')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--only', type=int, nargs='+')
    p.add_argument('--out', type=Path)
    p.add_argument('--s', type=float, nargs='+', default=[0., .25, .5, .625, .75, .875, 1.])
    p.add_argument('--reach', type=int, nargs='+', default=[REACH_MIN, 100, REACH_MAX])
    a = p.parse_args()
    if a.pilot:
        pilot(a.out or Path('datasets/cleaver_continuous_pilot'), a.s, a.reach)
    if a.build:
        build(a.out or Path('datasets/cleaver_continuous'), a.resume, a.only)


main = _main


if __name__ == '__main__':
    main()
