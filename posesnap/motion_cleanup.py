# SPDX-License-Identifier: GPL-3.0-or-later
"""Automatic F-Curve cleanup for retargeted VMD animations on MMR rigs."""

from __future__ import annotations

import math
import re
from typing import Any

from . import compat

_QUAT_PATH_RE = re.compile(r'^pose\.bones\[(?:"((?:\\.|[^"\\])*)"|\'((?:\\.|[^\'\\])*)\')\]\.rotation_quaternion$')
_LOC_PATH_RE = re.compile(r'^pose\.bones\[(?:"((?:\\.|[^"\\])*)"|\'((?:\\.|[^\'\\])*)\')\]\.location$')
_EULER_PATH_RE = re.compile(r'^pose\.bones\[(?:"((?:\\.|[^"\\])*)"|\'((?:\\.|[^\'\\])*)\')\]\.rotation_euler$')

_POLE_BONE_TOKENS = ("ik_target", "pole")
_IK_EFFECTOR_TOKENS = ("foot_ik", "hand_ik")
_EXCLUDED_BONE_PREFIXES = ("MorphRig_", "Fader_")
_ANY_BONE_PATH_RE = re.compile(r'^pose\.bones\[(?:"((?:\\.|[^"\\])*)"|\'((?:\\.|[^\'\\])*)\')\]')


def _extract_bone_name(pattern: re.Pattern[str], data_path: str) -> str | None:
    match = pattern.match(data_path or "")
    if match is None:
        return None
    raw = match.group(1) if match.group(1) is not None else match.group(2)
    if raw is None:
        return None
    return raw.replace('\\"', '"').replace("\\'", "'").replace("\\\\", "\\")


def _is_excluded_bone_path(data_path: str) -> bool:
    bname = _extract_bone_name(_ANY_BONE_PATH_RE, data_path)
    return bname is not None and bname.startswith(_EXCLUDED_BONE_PREFIXES)


def _fix_quaternion_flips(fcurves: Any) -> int:
    """Ensure consecutive quaternion keyframes stay in the same hemisphere (dot >= 0)."""
    groups: dict[str, dict[int, Any]] = {}
    for fc in fcurves:
        bname = _extract_bone_name(_QUAT_PATH_RE, getattr(fc, "data_path", ""))
        if bname is None:
            continue
        idx = int(getattr(fc, "array_index", -1))
        if 0 <= idx <= 3:
            groups.setdefault(bname, {})[idx] = fc

    flips_fixed = 0
    for channels in groups.values():
        if len(channels) < 4:
            continue
        frame_maps = [
            {round(float(kp.co.x), 3): kp for kp in channels[i].keyframe_points}
            for i in range(4)
        ]
        all_frames = sorted(
            set(frame_maps[0]) | set(frame_maps[1]) | set(frame_maps[2]) | set(frame_maps[3])
        )
        if len(all_frames) < 2:
            continue

        def _read_quat(frame_x: float) -> tuple[float, float, float, float]:
            return tuple(
                float(frame_maps[i][frame_x].co.y)
                if frame_x in frame_maps[i]
                else float(channels[i].evaluate(frame_x))
                for i in range(4)
            )

        prev_q = _read_quat(all_frames[0])
        changed = False
        for frame in all_frames[1:]:
            curr_q = _read_quat(frame)
            dot = sum(a * b for a, b in zip(prev_q, curr_q))
            if dot < 0.0:
                curr_q = tuple(-v for v in curr_q)
                for i in range(4):
                    kp = frame_maps[i].get(frame)
                    if kp is not None:
                        kp.co.y = -kp.co.y
                        kp.handle_left.y = -kp.handle_left.y
                        kp.handle_right.y = -kp.handle_right.y
                flips_fixed += 1
                changed = True
            prev_q = curr_q

        if changed:
            for i in range(4):
                channels[i].update()

    return flips_fixed


def _fix_euler_flips(fcurves: Any) -> int:
    """Unwrap sudden +/- 2*pi discontinuities on Euler rotation F-Curves."""
    flips_fixed = 0
    two_pi = 2.0 * math.pi
    for fc in fcurves:
        if _extract_bone_name(_EULER_PATH_RE, getattr(fc, "data_path", "")) is None:
            continue
        kps = list(fc.keyframe_points)
        if len(kps) < 2:
            continue
        changed = False
        offset = 0.0
        prev_y = float(kps[0].co.y)
        for kp in kps[1:]:
            val = float(kp.co.y) + offset
            diff = val - prev_y
            if abs(diff) > math.pi:
                turns = round(diff / two_pi)
                if turns != 0:
                    shift = -turns * two_pi
                    offset += shift
                    val += shift
                    flips_fixed += 1
            if abs(offset) > 1e-6:
                kp.co.y = val
                changed = True
            prev_y = val
        if changed:
            fc.update()
    return flips_fixed


def _find_spike_indices(
    xs: list[float],
    ys: list[float],
    cliff_tol: float,
    max_burst_keys: int = 8,
    max_burst_frames: float = 16.0,
) -> set[int]:
    """Detect 1-frame and short plateau glitch spikes on both flat and sloping curves."""
    n = len(xs)
    if n < 3:
        return set()

    spike_indices: set[int] = set()
    i = 1
    while i < n - 1:
        left = i - 1
        matched_end = -1
        max_j = min(n - 2, i + max_burst_keys - 1)
        for j in range(max_j, i - 1, -1):
            right = j + 1
            span = xs[right] - xs[left]
            if span <= 1e-6 or span > max_burst_frames:
                continue

            bridge_slope = abs(ys[right] - ys[left]) / max(span, 1.0)
            min_dev = max(cliff_tol, bridge_slope * 2.5)

            sign = 0
            valid = True
            for k in range(i, j + 1):
                base_k = ys[left] + (ys[right] - ys[left]) * ((xs[k] - xs[left]) / span)
                diff = ys[k] - base_k
                if abs(diff) <= min_dev:
                    valid = False
                    break
                cur_sign = 1 if diff > 0.0 else -1
                if sign == 0:
                    sign = cur_sign
                elif cur_sign != sign:
                    valid = False
                    break

            if not valid or sign == 0:
                continue
            # Require a sharp cliff away from the curve on entry and back toward it on exit.
            if (ys[i] - ys[left]) * sign <= cliff_tol or (ys[right] - ys[j]) * sign >= -cliff_tol:
                continue

            matched_end = j
            break

        if matched_end >= i:
            spike_indices.update(range(i, matched_end + 1))
            i = matched_end + 2
        else:
            i += 1

    return spike_indices


def _find_step_cliff_indices(xs: list[float], ys: list[float], step_tol: float) -> set[int]:
    """Detect sudden 1-frame vertical step jumps or step-undershoots on pole curves."""
    n = len(xs)
    if n < 4:
        return set()

    cliff_indices: set[int] = set()
    i = 1
    while i < n - 1:
        dx = xs[i] - xs[i - 1]
        if dx <= 0.0 or dx > 2.5:
            i += 1
            continue

        jump = abs(ys[i] - ys[i - 1])
        if jump <= step_tol:
            i += 1
            continue

        v_prev = abs(ys[i - 1] - ys[i - 2]) / max(xs[i - 1] - xs[i - 2], 1.0) if i >= 2 else 0.0
        v_next = abs(ys[i + 1] - ys[i]) / max(xs[i + 1] - xs[i], 1.0) if i + 1 < n else 0.0
        # Compare against the calmer side so step-undershoots (large v_next recovery) are still caught.
        calm_vel = min(v_prev, v_next) if (i >= 2 and i + 1 < n) else max(v_prev, v_next)
        if jump > max(step_tol, calm_vel * 3.5):
            cliff_indices.add(i)
            i += 2
        else:
            i += 1

    return cliff_indices


def _delete_indices_and_bezier_neighbors(fc: Any, indices_to_delete: list[int]) -> int:
    """Delete spike keyframes and set immediate surviving neighbors to AUTO_CLAMPED BEZIER."""
    if not indices_to_delete:
        return 0

    kps = fc.keyframe_points
    total = len(kps)
    del_set = set(indices_to_delete)

    neighbor_frames: set[float] = set()
    for idx in indices_to_delete:
        if idx - 1 >= 0 and (idx - 1) not in del_set:
            neighbor_frames.add(round(float(kps[idx - 1].co.x), 3))
        if idx + 1 < total and (idx + 1) not in del_set:
            neighbor_frames.add(round(float(kps[idx + 1].co.x), 3))

    for idx in sorted(del_set, reverse=True):
        kps.remove(kps[idx], fast=True)

    if neighbor_frames:
        for kp in kps:
            if round(float(kp.co.x), 3) in neighbor_frames:
                kp.interpolation = "BEZIER"
                kp.handle_left_type = "AUTO_CLAMPED"
                kp.handle_right_type = "AUTO_CLAMPED"

    fc.update()
    return len(del_set)


def _remove_random_spikes_once(fcurves: Any) -> int:
    """Single pass deleting glitch spike keyframes and smoothing their surviving neighbors."""
    spikes_removed = 0

    quat_groups: dict[str, dict[int, Any]] = {}
    pole_groups: dict[str, dict[int, Any]] = {}
    for fc in fcurves:
        data_path = getattr(fc, "data_path", "")
        if _is_excluded_bone_path(data_path):
            continue
        bname = _extract_bone_name(_QUAT_PATH_RE, data_path)
        if bname is not None:
            idx = int(getattr(fc, "array_index", -1))
            if 0 <= idx <= 3:
                quat_groups.setdefault(bname, {})[idx] = fc
            continue

        bname = _extract_bone_name(_LOC_PATH_RE, data_path)
        if bname is not None:
            lower = bname.lower()
            if any(tok in lower for tok in _POLE_BONE_TOKENS):
                idx = int(getattr(fc, "array_index", -1))
                if 0 <= idx <= 2:
                    pole_groups.setdefault(bname, {})[idx] = fc
                continue
            is_effector = any(tok in lower for tok in _IK_EFFECTOR_TOKENS)
            cliff_tol = 0.10 if is_effector else 0.14
        elif _extract_bone_name(_EULER_PATH_RE, data_path) is not None:
            cliff_tol = 0.50
        else:
            continue

        kps = fc.keyframe_points
        if len(kps) < 3:
            continue
        xs = [float(kp.co.x) for kp in kps]
        ys = [float(kp.co.y) for kp in kps]
        to_del = sorted(_find_spike_indices(xs, ys, cliff_tol=cliff_tol))
        spikes_removed += _delete_indices_and_bezier_neighbors(fc, to_del)

    for channels in quat_groups.values():
        spike_frames: set[float] = set()
        for fc in channels.values():
            kps = list(fc.keyframe_points)
            xs = [float(kp.co.x) for kp in kps]
            ys = [float(kp.co.y) for kp in kps]
            for idx in _find_spike_indices(xs, ys, cliff_tol=0.25):
                spike_frames.add(round(xs[idx], 3))

        if not spike_frames:
            continue

        # Remove synchronized across all 4 quaternion channels so W/X/Y/Z stay aligned.
        for fc in channels.values():
            to_del = [
                idx for idx, kp in enumerate(fc.keyframe_points)
                if round(float(kp.co.x), 3) in spike_frames
            ]
            _delete_indices_and_bezier_neighbors(fc, to_del)
        spikes_removed += len(spike_frames)

    for channels in pole_groups.values():
        pole_spike_frames: set[float] = set()
        for fc in channels.values():
            kps = list(fc.keyframe_points)
            if len(kps) < 3:
                continue
            xs = [float(kp.co.x) for kp in kps]
            ys = [float(kp.co.y) for kp in kps]
            curve_range = max(ys) - min(ys)
            cliff_tol = min(0.06, max(0.03, 0.14 * curve_range))
            spike_idx = _find_spike_indices(
                xs, ys, cliff_tol=cliff_tol, max_burst_keys=16, max_burst_frames=20.0
            )
            for idx in spike_idx:
                pole_spike_frames.add(round(xs[idx], 3))
            step_tol = min(0.065, max(0.04, 0.16 * curve_range))
            for idx in _find_step_cliff_indices(xs, ys, step_tol=step_tol):
                # Skip exit anchors of an already-detected spike burst so good neighbors survive.
                if (idx - 1) in spike_idx or idx in spike_idx:
                    continue
                pole_spike_frames.add(round(xs[idx], 3))

        if not pole_spike_frames:
            continue

        # Remove pole spikes across X/Y/Z together so the 3D pole path bridges cleanly.
        for fc in channels.values():
            to_del = [
                idx for idx, kp in enumerate(fc.keyframe_points)
                if round(float(kp.co.x), 3) in pole_spike_frames
            ]
            _delete_indices_and_bezier_neighbors(fc, to_del)
        spikes_removed += len(pole_spike_frames)

    return spikes_removed


def _remove_random_spikes(fcurves: Any) -> int:
    """Run up to two passes of spike deletion to catch back-to-back glitch bursts."""
    total_removed = 0
    for _ in range(2):
        removed = _remove_random_spikes_once(fcurves)
        total_removed += removed
        if removed == 0:
            break
    return total_removed


def _clamp_bezier_handles(fcurves: Any) -> None:
    """Use AUTO_CLAMPED handles on Bezier bone curves to stop floor-sink and hold overshoot."""
    for fc in fcurves:
        data_path = getattr(fc, "data_path", "")
        if not data_path.startswith("pose.bones[") or _is_excluded_bone_path(data_path):
            continue
        changed = False
        for kp in fc.keyframe_points:
            if kp.interpolation == "BEZIER":
                if kp.handle_left_type != "AUTO_CLAMPED" or kp.handle_right_type != "AUTO_CLAMPED":
                    kp.handle_left_type = "AUTO_CLAMPED"
                    kp.handle_right_type = "AUTO_CLAMPED"
                    changed = True
        if changed:
            fc.update()


def _simplify_redundant_keyframes(fcurves: Any) -> int:
    """Remove flat or collinear intermediate keyframes that add no motion within tolerance."""
    removed = 0
    for fc in fcurves:
        data_path = getattr(fc, "data_path", "")
        if not data_path.startswith("pose.bones[") or _is_excluded_bone_path(data_path):
            continue
        kps = fc.keyframe_points
        if len(kps) < 3:
            continue

        is_rot = "rotation_" in data_path
        is_foot_ik_loc = (not is_rot) and ".location" in data_path and "foot_ik" in data_path.lower()
        tol = 5e-4 if is_rot else 1e-4

        to_remove: list[int] = []
        last_kept = 0
        for i in range(1, len(kps) - 1):
            x0, y0 = float(kps[last_kept].co.x), float(kps[last_kept].co.y)
            x1, y1 = float(kps[i].co.x), float(kps[i].co.y)
            x2, y2 = float(kps[i + 1].co.x), float(kps[i + 1].co.y)
            # Keep rest-pose anchor keyframes in [0, 1] when motion starts later.
            if x1 <= 1.0 + 1e-4 and x2 > 1.0 + 1e-4:
                last_kept = i
                continue
            # Keep planted hold boundary keys on foot_ik location channels so holds never slide.
            if is_foot_ik_loc:
                d_prev = abs(y1 - y0)
                d_next = abs(y2 - y1)
                if (d_prev <= tol) != (d_next <= tol):
                    last_kept = i
                    continue
            span = x2 - x0
            if span <= 1e-6:
                to_remove.append(i)
                continue
            expected = y0 + (y2 - y0) * ((x1 - x0) / span)
            if abs(y1 - expected) <= tol and abs(y1 - y0) <= tol and abs(y2 - y1) <= tol:
                to_remove.append(i)
            else:
                last_kept = i

        if to_remove:
            for idx in reversed(to_remove):
                kps.remove(kps[idx], fast=True)
            fc.update()
            removed += len(to_remove)

    return removed


def cleanup_rig_action(target_rig: Any) -> dict[str, int]:
    """Run all automatic cleanup passes on a target rig's active Action."""
    stats = {
        "quat_flips": 0,
        "euler_flips": 0,
        "ik_spikes": 0,
        "keys_removed": 0,
    }
    if target_rig is None:
        return stats

    anim_data = getattr(target_rig, "animation_data", None)
    action = getattr(anim_data, "action", None) if anim_data is not None else None
    if action is None:
        return stats

    slot = getattr(anim_data, "action_slot", None)
    fcurves = compat.get_action_fcurves(action, slot)
    if not fcurves:
        return stats

    stats["quat_flips"] = _fix_quaternion_flips(fcurves)
    stats["euler_flips"] = _fix_euler_flips(fcurves)
    stats["ik_spikes"] = _remove_random_spikes(fcurves)
    stats["quat_flips"] += _fix_quaternion_flips(fcurves)
    stats["keys_removed"] = _simplify_redundant_keyframes(fcurves)
    _clamp_bezier_handles(fcurves)
    return stats
