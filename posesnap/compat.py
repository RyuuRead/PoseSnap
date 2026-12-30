# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender API compatibility helpers across Goo Engine 4.4, 4.5 LTS, and 5.0+."""

from __future__ import annotations

from typing import Any, Iterable

import bpy

_ICON_CACHE: frozenset[str] | None = None
_DEFAULT_CATEGORY = "PoseSnap"


def _is_layered_action_version() -> bool:
    # Blender 5.0 removed native Action.fcurves; mmd_tools may monkey-patch it back.
    return tuple(bpy.app.version[:3]) >= (5, 0, 0)


def _find_matching_object_slot(action: Any, obj_name: str) -> Any:
    slots = list(getattr(action, "slots", ()))
    for slot in slots:
        if getattr(slot, "target_id_type", None) == "OBJECT":
            if getattr(slot, "name_display", None) == obj_name:
                return slot
    if len(slots) == 1 and getattr(slots[0], "target_id_type", None) in ("OBJECT", "UNSPECIFIED"):
        return slots[0]
    return None


def ensure_action_and_slot(
    arm_obj: bpy.types.Object,
    action_name: str | None = None,
) -> tuple[bpy.types.Action, Any]:
    """Ensure the armature object has AnimationData, an Action, and a 5.0+ ActionSlot."""
    anim_data = arm_obj.animation_data
    if anim_data is None:
        anim_data = arm_obj.animation_data_create()

    action = anim_data.action
    if action is None:
        name = action_name or f"{arm_obj.name}Action"
        action = bpy.data.actions.new(name=name)
        anim_data.action = action

    if not hasattr(anim_data, "action_slot") or not hasattr(action, "slots"):
        return action, None

    slot = anim_data.action_slot
    if slot is None:
        slot = _find_matching_object_slot(action, arm_obj.name)
        if slot is None:
            slot = action.slots.new(id_type="OBJECT", name=arm_obj.name)
        anim_data.action_slot = slot

    return action, slot


def _resolve_slot_for_read(action: Any, slot: Any, ensure: bool) -> Any:
    if slot is not None:
        return slot
    slots = getattr(action, "slots", None)
    if slots:
        for candidate in slots:
            if getattr(candidate, "target_id_type", None) == "OBJECT":
                return candidate
        return slots[0]
    if ensure and hasattr(action, "slots"):
        return action.slots.new(id_type="OBJECT", name="Slot")
    return None


def get_action_fcurves(action: Any, slot: Any = None, ensure: bool = False) -> Any:
    """Return the F-Curve collection for an Action across Blender 4.4, 4.5, and 5.0+."""
    if action is None:
        return None

    if not _is_layered_action_version():
        return action.fcurves

    resolved_slot = _resolve_slot_for_read(action, slot, ensure=ensure)
    if resolved_slot is None:
        return None

    layers = getattr(action, "layers", None)
    if layers is None:
        return None

    for layer in layers:
        for strip in getattr(layer, "strips", ()):
            if getattr(strip, "type", None) != "KEYFRAME":
                continue
            channelbag = strip.channelbag(resolved_slot, ensure=ensure)
            if channelbag is not None:
                return channelbag.fcurves

    if not ensure:
        return None

    layer = layers[0] if len(layers) > 0 else layers.new(name="Layer")
    strip = layer.strips.new(type="KEYFRAME")
    channelbag = strip.channelbag(resolved_slot, ensure=True)
    return channelbag.fcurves if channelbag is not None else None


def count_action_fcurves(action: Any, slot: Any = None) -> int:
    """Count F-Curves on an Action for a specific slot or across all slots."""
    if action is None:
        return 0

    if not _is_layered_action_version():
        return len(action.fcurves)

    total = 0
    for layer in getattr(action, "layers", ()):
        for strip in getattr(layer, "strips", ()):
            if getattr(strip, "type", None) != "KEYFRAME":
                continue
            if slot is not None:
                channelbag = strip.channelbag(slot, ensure=False)
                if channelbag is not None:
                    total += len(channelbag.fcurves)
            else:
                for channelbag in getattr(strip, "channelbags", ()):
                    total += len(channelbag.fcurves)
    return total


def _rotation_data_path(pose_bone: bpy.types.PoseBone) -> str:
    mode = getattr(pose_bone, "rotation_mode", "QUATERNION")
    if mode == "QUATERNION":
        return "rotation_quaternion"
    if mode == "AXIS_ANGLE":
        return "rotation_axis_angle"
    return "rotation_euler"


def _ensure_id_action_and_slot(id_block: Any) -> tuple[Any, Any]:
    """Ensure id_block (Object or ShapeKey/Key) has an Action and Slot (Blender 4.4–5.2+)."""
    is_key = hasattr(id_block, "key_blocks")
    if is_key:
        anim_data = id_block.animation_data
        if anim_data is None:
            anim_data = id_block.animation_data_create()
        action = anim_data.action
        if action is None:
            action = bpy.data.actions.new(name=f"{id_block.name}Action")
            anim_data.action = action
        slot = getattr(anim_data, "action_slot", None)
        if hasattr(anim_data, "action_slot") and slot is None and hasattr(action, "slots"):
            for candidate in action.slots:
                if getattr(candidate, "target_id_type", None) == "KEY":
                    slot = candidate
                    break
            if slot is None:
                slot = action.slots.new(id_type="KEY", name=id_block.name)
            anim_data.action_slot = slot
        return action, slot

    return ensure_action_and_slot(id_block)


def bulk_write_fcurves(
    id_block: Any,
    samples_by_channel: dict[tuple[str, int, str], list[tuple[float, float]]],
    interpolation: str = "BEZIER",
    handle_type: str = "AUTO_CLAMPED",
) -> int:
    """Batch-write buffered (frame, value) samples into F-Curves using foreach_set.

    Keys in samples_by_channel are (data_path, array_index, group_name).
    Preserves any existing keyframes whose frame is <= 1.0 (e.g. rest-pose anchors)
    unless overwritten at the same frame.
    """
    if id_block is None or not samples_by_channel:
        return 0

    action, slot = _ensure_id_action_and_slot(id_block)
    fcurves = get_action_fcurves(action, slot, ensure=True)
    if fcurves is None:
        return 0

    fc_map: dict[tuple[str, int], Any] = {}
    for fc in fcurves:
        fc_map[(getattr(fc, "data_path", ""), int(getattr(fc, "array_index", 0)))] = fc

    is_bezier = interpolation == "BEZIER"
    written_curves = 0
    for (data_path, array_index, group_name), new_samples in samples_by_channel.items():
        if not new_samples:
            continue

        fc = fc_map.get((data_path, array_index))
        merged: dict[float, tuple[float, float]] = {}
        if fc is not None:
            kps = fc.keyframe_points
            for kp in kps:
                fx = float(kp.co.x)
                if fx <= 1.0 + 1e-4:
                    merged[round(fx, 4)] = (fx, float(kp.co.y))
        else:
            try:
                fc = fcurves.new(data_path=data_path, index=array_index, action_group=group_name or "")
            except TypeError:
                fc = fcurves.new(data_path=data_path, index=array_index)
                if group_name and hasattr(fc, "group") and hasattr(action, "groups"):
                    grp = action.groups.get(group_name) or action.groups.new(name=group_name)
                    fc.group = grp
            fc_map[(data_path, array_index)] = fc

        for fx, vy in new_samples:
            fxf = float(fx)
            merged[round(fxf, 4)] = (fxf, float(vy))

        ordered = sorted(merged.values(), key=lambda pair: pair[0])
        count = len(ordered)
        kps = fc.keyframe_points
        if len(kps) > 0:
            kps.clear()
        kps.add(count)

        flat_co: list[float] = []
        for fx, vy in ordered:
            flat_co.append(fx)
            flat_co.append(vy)
        kps.foreach_set("co", flat_co)

        if is_bezier:
            for kp in kps:
                kp.interpolation = "BEZIER"
                kp.handle_left_type = handle_type
                kp.handle_right_type = handle_type
        else:
            for kp in kps:
                kp.interpolation = interpolation

        fc.update()
        written_curves += 1

    # In Blender 4.4/4.5, creating F-Curves via action.fcurves.new() may auto-create a
    # 'Legacy Slot' without binding anim_data.action_slot. Ensure the slot is bound so
    # frame_set(), Timeline, and Graph Editor immediately evaluate all written curves.
    anim_data = getattr(id_block, "animation_data", None)
    if (
        anim_data is not None
        and hasattr(anim_data, "action_slot")
        and anim_data.action_slot is None
        and hasattr(action, "slots")
        and len(action.slots) > 0
    ):
        want_type = "KEY" if hasattr(id_block, "key_blocks") else "OBJECT"
        bound = None
        for candidate in action.slots:
            if getattr(candidate, "target_id_type", None) == want_type:
                bound = candidate
                break
        if bound is None:
            bound = action.slots[0]
        anim_data.action_slot = bound

    return written_curves


def insert_pose_keyframes(
    pose_bone: bpy.types.PoseBone,
    frame: float,
    do_loc: bool = True,
    do_rot: bool = True,
    do_scale: bool = False,
    group_name: str | None = None,
) -> None:
    """Insert location, rotation, and scale keyframes on a PoseBone safely across Blender versions."""
    arm_obj = pose_bone.id_data
    ensure_action_and_slot(arm_obj)

    group = group_name if group_name is not None else pose_bone.name
    paths: list[str] = []
    if do_loc:
        paths.append("location")
    if do_rot:
        paths.append(_rotation_data_path(pose_bone))
    if do_scale:
        paths.append("scale")

    for data_path in paths:
        pose_bone.keyframe_insert(data_path=data_path, frame=frame, group=group)


def insert_custom_prop_keyframe(
    pose_bone: bpy.types.PoseBone,
    prop_name: str,
    frame: float,
) -> None:
    """Insert a keyframe on a custom property of a PoseBone if the property exists."""
    if prop_name not in pose_bone:
        return

    ensure_action_and_slot(pose_bone.id_data)
    escaped = prop_name.replace('"', '\\"')
    pose_bone.keyframe_insert(
        data_path=f'["{escaped}"]',
        frame=frame,
        group=pose_bone.name,
    )


def insert_shape_key_keyframe(key_block: Any, frame: float) -> None:
    """Insert a value keyframe on a ShapeKey block across Blender 4.4, 4.5, and 5.0+."""
    shape_keys = getattr(key_block, "id_data", None)
    if shape_keys is not None and _is_layered_action_version():
        anim_data = shape_keys.animation_data
        if anim_data is None:
            anim_data = shape_keys.animation_data_create()
        action = anim_data.action
        if action is None:
            action = bpy.data.actions.new(name=f"{shape_keys.name}Action")
            anim_data.action = action
        if anim_data.action_slot is None:
            slot = None
            for candidate in getattr(action, "slots", ()):
                if getattr(candidate, "target_id_type", None) == "KEY":
                    slot = candidate
                    break
            if slot is None:
                slot = action.slots.new(id_type="KEY", name=shape_keys.name)
            anim_data.action_slot = slot

    key_block.keyframe_insert(data_path="value", frame=frame)


def _rest_value_for_fcurve(data_path: str, array_index: int) -> float | None:
    if data_path.startswith("pose.bones["):
        if data_path.endswith("].rotation_quaternion"):
            return 1.0 if array_index == 0 else 0.0
        if data_path.endswith("].location") or data_path.endswith("].rotation_euler"):
            return 0.0
        if data_path.endswith("].rotation_axis_angle"):
            return 0.0
        if data_path.endswith("].scale"):
            return 1.0
        return None
    if data_path.startswith("key_blocks[") and data_path.endswith("].value"):
        return 0.0
    return None


def ensure_rest_pose_anchors(
    id_block: Any,
    first_motion_frame: float,
    anchor_frames: tuple[int, ...] = (0, 1),
) -> int:
    """Lock rest values at anchor_frames on F-Curves that have no keys before first_motion_frame."""
    if id_block is None or first_motion_frame <= 1:
        return 0

    anchors = [float(f) for f in anchor_frames if float(f) < float(first_motion_frame) - 1e-4]
    if not anchors:
        return 0

    anim_data = getattr(id_block, "animation_data", None)
    action = getattr(anim_data, "action", None) if anim_data is not None else None
    if action is None:
        return 0

    slot = getattr(anim_data, "action_slot", None)
    fcurves = get_action_fcurves(action, slot)
    if not fcurves:
        return 0

    anchored = 0
    for fc in fcurves:
        rest_val = _rest_value_for_fcurve(
            getattr(fc, "data_path", ""),
            int(getattr(fc, "array_index", 0)),
        )
        if rest_val is None:
            continue
        kps = fc.keyframe_points
        if not kps:
            continue
        if any(float(kp.co.x) < float(first_motion_frame) - 1e-4 for kp in kps):
            continue

        for frame_x in anchors:
            kp = kps.insert(frame_x, rest_val, options={"FAST"})
            kp.interpolation = "BEZIER"
            kp.handle_left_type = "AUTO_CLAMPED"
            kp.handle_right_type = "AUTO_CLAMPED"
        fc.update()
        anchored += 1

    return anchored


def clear_keyframes_except_rest(
    id_block: Any,
    rest_max_frame: float = 1.0,
    allowed_data_paths: set[str] | None = None,
    excluded_bone_prefixes: tuple[str, ...] = (),
) -> int:
    """Remove keyframes after rest_max_frame while keeping rest pose keys at frames 0-1."""
    if id_block is None:
        return 0

    anim_data = getattr(id_block, "animation_data", None)
    action = getattr(anim_data, "action", None) if anim_data is not None else None
    if action is None:
        return 0

    slot = getattr(anim_data, "action_slot", None)
    fcurves = get_action_fcurves(action, slot)
    if not fcurves:
        return 0

    removed = 0
    cutoff = float(rest_max_frame) + 1e-4
    for fc in fcurves:
        dp = getattr(fc, "data_path", "")
        if allowed_data_paths is not None and dp not in allowed_data_paths:
            continue
        if excluded_bone_prefixes and dp.startswith('pose.bones["'):
            end_q = dp.find('"]', 12)
            if end_q != -1:
                bname = dp[12:end_q].replace('\\"', '"').replace("\\\\", "\\")
                if bname.startswith(excluded_bone_prefixes):
                    continue
        kps = fc.keyframe_points
        to_del = [idx for idx, kp in enumerate(kps) if float(kp.co.x) > cutoff]
        if to_del:
            for idx in reversed(to_del):
                kps.remove(kps[idx], fast=True)
            fc.update()
            removed += len(to_del)

    return removed


def _load_icon_names() -> frozenset[str]:
    global _ICON_CACHE
    if _ICON_CACHE is not None:
        return _ICON_CACHE

    rna = bpy.types.UILayout.bl_rna
    prop = rna.properties.get("icon")
    if prop is not None and hasattr(prop, "enum_items"):
        _ICON_CACHE = frozenset(prop.enum_items.keys())
        return _ICON_CACHE

    # Blender 4.4+ stores the icon enum on UILayout function parameters rather than properties.
    for fn_name in ("label", "prop", "operator"):
        fn = rna.functions.get(fn_name)
        if fn is None:
            continue
        param = fn.parameters.get("icon")
        if param is not None and hasattr(param, "enum_items"):
            _ICON_CACHE = frozenset(param.enum_items.keys())
            return _ICON_CACHE

    _ICON_CACHE = frozenset({"NONE"})
    return _ICON_CACHE


def safe_icon(icon_name: str, fallback: str = "NONE") -> str:
    """Validate a Blender UI icon name lazily and fall back safely if unavailable."""
    try:
        icons = _load_icon_names()
    except Exception:
        return fallback or "NONE"

    if icon_name in icons:
        return icon_name
    if fallback in icons:
        return fallback
    return "NONE"


def detect_mmr_category() -> str | None:
    """Detect the N-Panel category used by MikuMikuRig if its panels are registered."""
    for panel_id in ("SCENE_PT_MMR_Rig_0", "SCENE_PT_MMR_Rig_1"):
        panel_cls = getattr(bpy.types, panel_id, None)
        category = getattr(panel_cls, "bl_category", None) if panel_cls is not None else None
        if category:
            return str(category)

    fallback_category: str | None = None
    for attr_name in dir(bpy.types):
        if "_PT_MMR_" not in attr_name:
            continue
        panel_cls = getattr(bpy.types, attr_name, None)
        if panel_cls is None:
            continue
        if getattr(panel_cls, "bl_space_type", None) != "VIEW_3D":
            continue
        category = getattr(panel_cls, "bl_category", None)
        if not category:
            continue
        # MMR registers its Key Options panel under "Tool", so prefer non-Tool MMR tabs first.
        if category != "Tool":
            return str(category)
        if fallback_category is None:
            fallback_category = str(category)

    return fallback_category


def resolve_panel_category(dock_in_mmr: bool) -> str:
    """Return the MMR N-Panel tab category when docking is enabled and MMR is active."""
    if dock_in_mmr:
        mmr_category = detect_mmr_category()
        if mmr_category:
            return mmr_category
    return _DEFAULT_CATEGORY


def refresh_panel_category(panel_classes: Iterable[type], dock_in_mmr: bool) -> str:
    """Update bl_category on registered panels and re-register any whose category changed."""
    category = resolve_panel_category(dock_in_mmr)
    for panel_cls in panel_classes:
        if getattr(panel_cls, "bl_category", None) == category:
            continue
        was_registered = bool(getattr(panel_cls, "is_registered", False))
        if was_registered:
            bpy.utils.unregister_class(panel_cls)
        panel_cls.bl_category = category
        if was_registered:
            bpy.utils.register_class(panel_cls)
    return category
