#!/usr/bin/env python3
"""
Generates a realistic, mobile-friendly adult military soldier character using
Blender 4.2+ and MPFB2 with strictly verified CC0 1.0 MakeHuman assets.

Outputs:
  - assets/characters/player_soldier.glb     (rigged, textured, idle clip, ~20-26k tris)
  - docs/player_character_preview_full.png   (Cycles studio preview: full 3/4 view)
  - docs/player_character_preview_bust.png   (Cycles studio preview: upper body close-up)

Every MakeHuman asset used is CC0 1.0 (see ASSETS.md).
"""

import importlib
import math
import os
import sys

import bmesh
import bpy
from mathutils import Euler, Matrix, Quaternion, Vector


def dynamic_import(absolute_package_str, key):
    for amod in sys.modules:
        if amod.endswith(absolute_package_str):
            mpfb_mod = importlib.import_module(amod)
            if not hasattr(mpfb_mod, key):
                raise AttributeError(f"Module {amod} does not have attribute {key}")
            return getattr(mpfb_mod, key)
    raise ValueError(f"No module found with name ending in {absolute_package_str}")


def enable_mpfb():
    if not any("mpfb" in k for k in bpy.context.preferences.addons.keys()):
        for name in ("mpfb", "bl_ext.user_default.mpfb"):
            try:
                bpy.ops.preferences.addon_enable(module=name)
                print(f"[build-char] Enabled addon: {name}")
                break
            except Exception as exc:
                print(f"[build-char] addon_enable({name}) failed: {exc}")


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def set_macro_targets(basemesh, TargetService):
    macros = {
        "macrodetails/Gender": 1.0,
        "macrodetails/Age": 0.58,
        "macrodetails/Muscle": 0.74,
        "macrodetails/Weight": 0.46,
        "macrodetails/Height": 0.58,
        "macrodetails-universal/Muscle": 0.74,
        "macrodetails-universal/Weight": 0.46,
        "macrodetails-height/Height": 0.58,
        "macrodetails-proportions/BodyProportions": 0.62,
    }
    for name, val in macros.items():
        try:
            TargetService.set_target_value(basemesh, name, val)
        except Exception:
            pass
    try:
        TargetService.reapply_macro_details(basemesh)
    except Exception:
        pass


def tint_material_albedo(obj, rgb_mult, roughness=0.78, metallic=0.0, coat=0.0, desaturate=0.0):
    """Bakes RGB tint/desaturation into a packed copy of the image so glTF exports it cleanly."""
    if not obj or obj.type != "MESH":
        return
    for slot in obj.material_slots:
        mat = slot.material
        if not mat or not mat.use_nodes:
            continue
        nt = mat.node_tree
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if not bsdf:
            continue
        bsdf.inputs["Metallic"].default_value = metallic
        if not bsdf.inputs["Roughness"].is_linked:
            bsdf.inputs["Roughness"].default_value = roughness
        if "Coat Weight" in bsdf.inputs:
            bsdf.inputs["Coat Weight"].default_value = coat

        bc = bsdf.inputs["Base Color"]
        if (rgb_mult != (1.0, 1.0, 1.0) or desaturate > 0.0) and bc.is_linked:
            src_node = bc.links[0].from_socket.node
            if src_node.type == "TEX_IMAGE" and src_node.image:
                img = src_node.image.copy()
                img.name = f"{src_node.image.name}_tinted"
                px = list(img.pixels[:])
                mr, mg, mb = rgb_mult
                for i in range(0, len(px), 4):
                    r, g, b = px[i], px[i + 1], px[i + 2]
                    if desaturate > 0.0:
                        lum = 0.299 * r + 0.587 * g + 0.114 * b
                        r = r + (lum - r) * desaturate
                        g = g + (lum - g) * desaturate
                        b = b + (lum - b) * desaturate
                    px[i] = min(1.0, max(0.0, r * mr))
                    px[i + 1] = min(1.0, max(0.0, g * mg))
                    px[i + 2] = min(1.0, max(0.0, b * mb))
                img.pixels.foreach_set(px)
                img.pack()
                src_node.image = img
        elif rgb_mult != (1.0, 1.0, 1.0):
            bc.default_value = (rgb_mult[0], rgb_mult[1], rgb_mult[2], 1.0)


def make_mat(name, base_rgba, roughness=0.86, metallic=0.04):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].default_value = base_rgba
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    return mat


def add_box(bm, center, half_size, mat_idx=0, bevel=0.008, rot_x=0.0):
    mat = (
        Matrix.Translation(Vector(center))
        @ Euler((rot_x, 0.0, 0.0), "XYZ").to_matrix().to_4x4()
        @ Matrix.Diagonal((half_size[0] * 2, half_size[1] * 2, half_size[2] * 2, 1.0))
    )
    ret = bmesh.ops.create_cube(bm, size=1.0, matrix=mat)
    verts = ret["verts"]
    edges = list({e for v in verts for e in v.link_edges})
    faces = list({f for v in verts for f in v.link_faces})
    for f in faces:
        f.material_index = mat_idx
    if bevel > 0.0:
        bmesh.ops.bevel(bm, geom=edges, offset=bevel, segments=1, affect="EDGES", clamp_overlap=True)


def trim_hair_under_helmet(hair_obj, helmet_obj):
    """Removes hair vertices inside/above the helmet shell so zero hair pokes through."""
    if not hair_obj or not helmet_obj:
        return
    hverts = [helmet_obj.matrix_world @ v.co for v in helmet_obj.data.vertices]
    if not hverts:
        return
    brim_z = min(v.z for v in hverts if abs(v.x) < 0.08 and v.y < 0.02) + 0.065
    # Better: find rim height near side/back of helmet (above ears)
    side_z = [v.z for v in hverts if abs(v.x) > 0.08]
    if side_z:
        brim_z = min(side_z) + 0.008

    bm = bmesh.new()
    bm.from_mesh(hair_obj.data)
    mw = hair_obj.matrix_world
    to_del = []
    for v in bm.verts:
        wz = (mw @ v.co).z
        if wz > brim_z:
            to_del.append(v)
    if to_del:
        bmesh.ops.delete(bm, geom=to_del, context="VERTS")
    bm.normal_update()
    bm.to_mesh(hair_obj.data)
    bm.free()
    hair_obj.data.update()
    print(f"[build-char] Trimmed {len(to_del)} hair verts above helmet brim z={brim_z:.3f}")


def build_tactical_plate_carrier(rig, ref_mesh):
    """Builds a snug, form-fitting ballistic plate carrier vest, curved straps & duty belt."""
    def bone_head(names):
        for n in names:
            if n in rig.data.bones:
                return rig.matrix_world @ rig.data.bones[n].head_local
        return None

    pelvis = bone_head(["pelvis", "Hips", "root"])
    spine2 = bone_head(["spine_02", "spine_01", "Spine1"])
    spine3 = bone_head(["spine_03", "Spine2"])
    neck = bone_head(["neck_01", "Neck"])
    if not (pelvis and spine2 and spine3 and neck):
        return None

    world_pts = [ref_mesh.matrix_world @ v.co for v in ref_mesh.data.vertices]
    # Measure exact chest profile right below collarbone
    plate_top = neck.z - 0.085
    plate_bot = pelvis.z + 0.145
    plate_cz = (plate_top + plate_bot) * 0.5
    plate_hz = (plate_top - plate_bot) * 0.5

    chest_pts = [p for p in world_pts if (plate_bot + 0.03) <= p.z <= (plate_top - 0.01) and abs(p.x) < 0.18]
    front_y = min(p.y for p in chest_pts)
    back_y = max(p.y for p in chest_pts)
    half_x = max(abs(p.x) for p in chest_pts)

    # Sample exact sweater shoulder surface at strap X = ±0.088 (avoiding neck collar!)
    def sample_z_at(x, y):
        cands = [p.z for p in world_pts if abs(p.x - x) < 0.025 and abs(p.y - y) < 0.035 and p.z > spine3.z]
        return max(cands) if cands else (neck.z - 0.05)

    def sample_y_front(x, z):
        cands = [p.y for p in world_pts if abs(p.x - x) < 0.035 and abs(p.z - z) < 0.035]
        return min(cands) if cands else front_y

    def sample_y_back(x, z):
        cands = [p.y for p in world_pts if abs(p.x - x) < 0.035 and abs(p.z - z) < 0.035]
        return max(cands) if cands else back_y

    wz = pelvis.z + 0.035
    waist_pts = [p for p in world_pts if abs(p.z - wz) < 0.035 and abs(p.x) < 0.19]
    wf_y = min(p.y for p in waist_pts)
    wb_y = max(p.y for p in waist_pts)
    w_hx = max(abs(p.x) for p in waist_pts)

    mesh = bpy.data.meshes.new("TacticalPlateCarrierMesh")
    obj = bpy.data.objects.new("TacticalPlateCarrier", mesh)
    bpy.context.collection.objects.link(obj)

    obj.data.materials.append(make_mat("Vest_Olive", (0.095, 0.115, 0.075, 1.0), roughness=0.88, metallic=0.03))
    obj.data.materials.append(make_mat("Vest_Coyote", (0.145, 0.130, 0.088, 1.0), roughness=0.90, metallic=0.02))
    obj.data.materials.append(make_mat("Vest_Hardware", (0.045, 0.048, 0.052, 1.0), roughness=0.58, metallic=0.45))

    bm = bmesh.new()
    front_cy = front_y - 0.011
    back_cy = back_y + 0.011
    plate_hx = min(0.122, half_x * 0.68)

    # Front plate carrier hugging chest
    add_box(bm, (0.0, front_cy, plate_cz), (plate_hx, 0.017, plate_hz), mat_idx=0, bevel=0.011, rot_x=math.radians(2.0))
    # Upper admin velcro panel
    add_box(bm, (0.0, front_cy - 0.016, plate_cz + plate_hz * 0.48), (plate_hx * 0.70, 0.006, 0.036), mat_idx=1, bevel=0.003)
    # 3 rifle mag pouches across lower front
    for px in (-0.068, 0.0, 0.068):
        add_box(bm, (px, front_cy - 0.020, plate_cz - plate_hz * 0.34), (0.027, 0.015, 0.058), mat_idx=1, bevel=0.005)
        add_box(bm, (px, front_cy - 0.030, plate_cz - plate_hz * 0.14), (0.025, 0.006, 0.016), mat_idx=0, bevel=0.003)

    # Back ballistic plate carrier + hydration pouch
    add_box(bm, (0.0, back_cy, plate_cz + 0.005), (plate_hx, 0.017, plate_hz * 0.98), mat_idx=0, bevel=0.011, rot_x=math.radians(-2.0))
    add_box(bm, (0.0, back_cy + 0.019, plate_cz + 0.004), (plate_hx * 0.72, 0.015, plate_hz * 0.70), mat_idx=1, bevel=0.008)

    # Form-fitting segmented shoulder straps draped directly along the shoulder curve!
    def add_strap_ribbon(sx, half_w=0.022, thick=0.011):
        # 5 points from front plate top -> front slope -> apex -> back slope -> back plate top
        y_fp = sample_y_front(sx, plate_top - 0.01) - 0.008
        y_bp = sample_y_back(sx, plate_top - 0.01) + 0.008
        y_mid = (y_fp + y_bp) * 0.5
        z_apex = sample_z_at(sx, y_mid) + 0.006
        y_fs = (y_fp + y_mid) * 0.5
        y_bs = (y_bp + y_mid) * 0.5
        pts = [
            Vector((sx, y_fp, plate_top - 0.015)),
            Vector((sx, y_fs - 0.010, sample_z_at(sx, y_fs) - 0.012)),
            Vector((sx, y_mid, z_apex)),
            Vector((sx, y_bs + 0.010, sample_z_at(sx, y_bs) - 0.012)),
            Vector((sx, y_bp, plate_top - 0.015)),
        ]
        rings = []
        for idx, p in enumerate(pts):
            if idx == 0:
                tang = (pts[1] - pts[0]).normalized()
            elif idx == len(pts) - 1:
                tang = (pts[-1] - pts[-2]).normalized()
            else:
                tang = (pts[idx + 1] - pts[idx - 1]).normalized()
            side = Vector((1.0, 0.0, 0.0))
            nrm = side.cross(tang).normalized()
            if nrm.z < 0 and idx == 2:
                nrm = -nrm
            ring = [
                bm.verts.new(p - side * half_w - nrm * thick),
                bm.verts.new(p + side * half_w - nrm * thick),
                bm.verts.new(p + side * half_w + nrm * thick),
                bm.verts.new(p - side * half_w + nrm * thick),
            ]
            rings.append(ring)
        for i in range(len(rings) - 1):
            a, b = rings[i], rings[i + 1]
            for k in range(4):
                kn = (k + 1) % 4
                f = bm.faces.new((a[k], a[kn], b[kn], b[k]))
                f.material_index = 0
        # Small dark buckle where strap meets front plate
        add_box(bm, (sx, y_fp - 0.008, plate_top - 0.004), (0.020, 0.007, 0.014), mat_idx=2, bevel=0.002)

    add_strap_ribbon(-0.088)
    add_strap_ribbon(0.088)

    # Snug side cummerbund hugging torso ribs (inside sleeve width)
    mid_y = (front_cy + back_cy) * 0.5
    strap_hy = (back_cy - front_cy) * 0.5
    cumb_hx = min(half_x * 0.78, 0.140)
    for side in (-1.0, 1.0):
        add_box(bm, (side * cumb_hx, mid_y, plate_cz - 0.042), (0.012, strap_hy * 0.84, 0.048), mat_idx=0, bevel=0.005)
        add_box(bm, (side * (cumb_hx + 0.012), mid_y - 0.015, plate_cz - 0.048), (0.011, 0.030, 0.040), mat_idx=1, bevel=0.004)

    # Snug dark matte duty belt + buckle + small side pouches
    belt_cy = (wf_y + wb_y) * 0.5
    belt_hy = (wb_y - wf_y) * 0.5 + 0.006
    belt_hx = w_hx * 0.99
    add_box(bm, (0.0, belt_cy, wz), (belt_hx, belt_hy, 0.020), mat_idx=2, bevel=0.004)
    add_box(bm, (0.0, wf_y - 0.010, wz), (0.024, 0.006, 0.022), mat_idx=2, bevel=0.002)
    add_box(bm, (-belt_hx - 0.008, belt_cy - 0.004, wz - 0.016), (0.014, 0.032, 0.038), mat_idx=1, bevel=0.004)
    add_box(bm, (belt_hx + 0.008, belt_cy - 0.004, wz - 0.016), (0.013, 0.028, 0.034), mat_idx=1, bevel=0.004)

    uv_layer = bm.loops.layers.uv.new("UVMap")
    for f in bm.faces:
        for loop in f.loops:
            co = loop.vert.co
            loop[uv_layer].uv = (co.x * 2.5 + 0.5, co.z * 2.5 + 0.5)

    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()
    for poly in mesh.polygons:
        poly.use_smooth = True

    obj.parent = rig
    mod = obj.modifiers.new(name="Armature", type="ARMATURE")
    mod.object = rig

    spine_name = next((n for n in ("spine_02", "spine_01", "Spine1", "spine_03") if n in rig.data.bones), rig.data.bones[0].name)
    pelvis_name = next((n for n in ("pelvis", "Hips", "root") if n in rig.data.bones), spine_name)
    vg_spine = obj.vertex_groups.new(name=spine_name)
    vg_pelvis = obj.vertex_groups.new(name=pelvis_name)
    for v in obj.data.vertices:
        if v.co.z < wz + 0.055:
            vg_pelvis.add([v.index], 1.0, "REPLACE")
        else:
            vg_spine.add([v.index], 1.0, "REPLACE")
    return obj


def downscale_packed_images():
    """Caps texture resolutions for crisp, mobile-friendly GLB size (skin 1024, garments/normals 512)."""
    seen = set()
    for img in bpy.data.images:
        if img.name in seen or img.size[0] == 0 or img.size[1] == 0:
            continue
        seen.add(img.name)
        w, h = img.size[0], img.size[1]
        nl = img.name.lower()
        limit = 1024 if ("middleage_lightskinned" in nl) else 512
        if max(w, h) > limit:
            scale = limit / max(w, h)
            nw = max(16, int(round(w * scale)))
            nh = max(16, int(round(h * scale)))
            print(f"[build-char] Scaling image {img.name}: {w}x{h} -> {nw}x{nh}")
            img.scale(nw, nh)
        try:
            img.pack()
        except Exception:
            pass


def world_axis_delta_quat(pose_bone, rig, target_world_dir_vec, blend=1.0):
    """Computes a local rotation quaternion that swings a bone's rest axis toward a desired world direction."""
    # Bone's rest direction in world space (along local +Y of the bone)
    bone_rest_mat = (rig.matrix_world @ pose_bone.bone.matrix_local).to_3x3()
    rest_dir = (bone_rest_mat @ Vector((0.0, 1.0, 0.0))).normalized()
    tgt = target_world_dir_vec.normalized()
    q_world = rest_dir.rotation_difference(tgt)
    if blend < 1.0:
        q_world = Quaternion().slerp(q_world, blend)
    # Convert world-space delta to bone-local delta
    q_local = bone_rest_mat.inverted().to_quaternion() @ q_world @ bone_rest_mat.to_quaternion()
    return q_local


def add_breathing_idle_action(rig):
    """Creates a realistic 2.4s tactical breathing idle clip with arms relaxed naturally at sides."""
    rig.animation_data_create()
    action = bpy.data.actions.new(name="idle")
    rig.animation_data.action = action

    scene = bpy.context.scene
    scene.render.fps = 24
    scene.frame_start = 1
    scene.frame_end = 49

    pb = rig.pose.bones
    for b in pb:
        b.rotation_mode = "QUATERNION"

    def find_pb(names):
        for n in names:
            if n in pb:
                return pb[n]
        return None

    upper_l = find_pb(["upperarm_l", "LeftArm"])
    upper_r = find_pb(["upperarm_r", "RightArm"])
    lower_l = find_pb(["lowerarm_l", "LeftForeArm"])
    lower_r = find_pb(["lowerarm_r", "RightForeArm"])
    spine2 = find_pb(["spine_02", "Spine1"])
    spine3 = find_pb(["spine_03", "Spine2"])
    head = find_pb(["head", "Head"])

    # Compute exact world-space relaxed standing arm targets (down & slightly out, elbows gently bent forward!)
    # MakeHuman faces -Y in Blender; left arm is +X, right arm is -X
    q_ul_base = world_axis_delta_quat(upper_l, rig, Vector((0.26, -0.06, -0.96))) if upper_l else Quaternion()
    q_ur_base = world_axis_delta_quat(upper_r, rig, Vector((-0.26, -0.06, -0.96))) if upper_r else Quaternion()
    q_ll_base = world_axis_delta_quat(lower_l, rig, Vector((0.18, -0.34, -0.92))) if lower_l else Quaternion()
    q_lr_base = world_axis_delta_quat(lower_r, rig, Vector((-0.18, -0.34, -0.92))) if lower_r else Quaternion()

    # Forearm is child of upperarm, so remove parent rotation before setting local forearm rotation
    if lower_l and upper_l:
        q_ll_base = q_ul_base.inverted() @ q_ll_base
    if lower_r and upper_r:
        q_lr_base = q_ur_base.inverted() @ q_lr_base

    def key_q(bone, frame, q):
        if bone is None:
            return
        bone.rotation_quaternion = q
        bone.keyframe_insert(data_path="rotation_quaternion", frame=frame)

    for f in [1, 13, 25, 37, 49]:
        phase = ((f - 1) / 48.0) * math.tau
        breath = math.sin(phase)
        scan = math.sin(phase * 0.5)

        if upper_l:
            sway_l = Euler((math.radians(1.4 * breath), 0.0, 0.0), "XYZ").to_quaternion()
            key_q(upper_l, f, q_ul_base @ sway_l)
        if upper_r:
            sway_r = Euler((math.radians(1.4 * breath), 0.0, 0.0), "XYZ").to_quaternion()
            key_q(upper_r, f, q_ur_base @ sway_r)
        if lower_l:
            bend_l = Euler((math.radians(1.2 * breath), 0.0, 0.0), "XYZ").to_quaternion()
            key_q(lower_l, f, q_ll_base @ bend_l)
        if lower_r:
            bend_r = Euler((math.radians(1.2 * breath), 0.0, 0.0), "XYZ").to_quaternion()
            key_q(lower_r, f, q_lr_base @ bend_r)
        if spine2:
            key_q(spine2, f, Euler((math.radians(1.6 * breath), 0.0, 0.0), "XYZ").to_quaternion())
        if spine3:
            key_q(spine3, f, Euler((math.radians(1.2 * breath), math.radians(0.6 * scan), 0.0), "XYZ").to_quaternion())
        if head:
            key_q(head, f, Euler((math.radians(-0.8 + 0.6 * breath), math.radians(3.5 * scan), 0.0), "XYZ").to_quaternion())

    if action.fcurves:
        for fc in action.fcurves:
            for kp in fc.keyframe_points:
                kp.interpolation = "BEZIER"

    # Push to NLA track named 'idle' AND keep active action set for preview frame 13
    track = rig.animation_data.nla_tracks.new()
    track.name = "idle"
    strip = track.strips.new("idle", 1, action)
    strip.name = "idle"
    scene.frame_set(13)
    bpy.context.view_layer.update()


def ground_and_count(export_objs):
    bpy.context.view_layer.update()
    total_tris = 0
    min_z = float("inf")
    max_z = float("-inf")
    for obj in export_objs:
        if obj.type != "MESH":
            continue
        deps = bpy.context.evaluated_depsgraph_get()
        eval_obj = obj.evaluated_get(deps)
        mesh = eval_obj.to_mesh()
        mesh.calc_loop_triangles()
        total_tris += len(mesh.loop_triangles)
        for v in mesh.vertices:
            wz = (eval_obj.matrix_world @ v.co).z
            if wz < min_z:
                min_z = wz
            if wz > max_z:
                max_z = wz
        eval_obj.to_mesh_clear()
    return total_tris, min_z, max_z


def optimize_polycount(export_objs):
    """Per-mesh mobile optimization: decimate ONLY the dense M1 helmet netting while keeping clothes/face clean."""
    for obj in export_objs:
        if obj.type != "MESH":
            continue
        for mod in list(obj.modifiers):
            if mod.type == "SUBSURF":
                obj.modifiers.remove(mod)

    print("[build-char] Per-mesh triangle counts (before optimize):")
    for obj in export_objs:
        if obj.type != "MESH":
            continue
        t, _, _ = ground_and_count([obj])
        print(f"  - {obj.name}: {t} tris")

    # Decimate the ultra-dense M1 helmet netting (72k tris -> ~13k) and simplify body mesh (16k -> ~9k)
    for obj in export_objs:
        if obj.type != "MESH":
            continue
        nl = obj.name.lower()
        ratio = None
        if "helmet" in nl:
            ratio = 0.18
        elif nl == "human_export" and len(obj.data.polygons) > 3500:
            ratio = 0.56
        elif "gloves" in nl and len(obj.data.polygons) > 1500:
            ratio = 0.55
        elif "boots" in nl and len(obj.data.polygons) > 1500:
            ratio = 0.55
        if ratio is not None:
            if obj.data.shape_keys:
                bpy.context.view_layer.objects.active = obj
                bpy.ops.object.shape_key_remove(all=True, apply_mix=True)
            mod = obj.modifiers.new(name="MobileDecimate", type="DECIMATE")
            mod.ratio = ratio
            bpy.context.view_layer.objects.active = obj
            bpy.ops.object.modifier_move_to_index(modifier=mod.name, index=0)
            bpy.ops.object.modifier_apply(modifier=mod.name)

    total = 0
    print("[build-char] Per-mesh triangle counts (after optimize):")
    for obj in export_objs:
        if obj.type != "MESH":
            continue
        t, _, _ = ground_and_count([obj])
        total += t
        print(f"  - {obj.name}: {t} tris")
    print(f"[build-char] TOTAL TRIANGLES: {total}")
    return total


def render_preview(preview_path):
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 28
    scene.cycles.use_denoising = False
    scene.render.image_settings.file_format = "PNG"

    world = bpy.data.worlds.new("PreviewWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.045, 0.055, 0.075, 1.0)
        bg.inputs["Strength"].default_value = 0.9

    bpy.ops.mesh.primitive_plane_add(size=8.0, location=(0.0, 0.0, 0.0))
    ground = bpy.context.active_object
    ground.data.materials.append(make_mat("GroundMat", (0.09, 0.10, 0.12, 1.0), roughness=0.72, metallic=0.05))

    def add_area(name, loc, target, energy, color, size):
        ld = bpy.data.lights.new(name=name, type="AREA")
        ld.energy = energy
        ld.color = color
        ld.size = size
        lo = bpy.data.objects.new(name=name, object_data=ld)
        bpy.context.collection.objects.link(lo)
        lo.location = Vector(loc)
        lo.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()

    add_area("KeyLight", (-2.2, -2.8, 2.5), (0.0, 0.0, 0.95), 250.0, (1.0, 0.93, 0.85), 1.6)
    add_area("FillLight", (2.5, -2.0, 1.7), (0.0, 0.0, 0.95), 95.0, (0.68, 0.80, 1.0), 2.2)
    add_area("RimLight", (1.2, 2.8, 2.4), (0.0, 0.0, 1.2), 200.0, (0.72, 0.88, 1.0), 1.4)

    cam_data = bpy.data.cameras.new("PreviewCam")
    cam_obj = bpy.data.objects.new("PreviewCam", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    def aim(loc, target, lens=52.0):
        cam_data.lens = lens
        cam_obj.location = Vector(loc)
        cam_obj.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()

    os.makedirs(os.path.dirname(preview_path), exist_ok=True)
    full_path = preview_path.replace(".png", "_full.png")
    bust_path = preview_path.replace(".png", "_bust.png")

    scene.render.resolution_x = 540
    scene.render.resolution_y = 760
    aim((-0.95, -3.00, 1.12), (0.0, 0.0, 0.90), lens=54.0)
    scene.render.filepath = full_path
    bpy.ops.render.render(write_still=True)

    aim((0.52, -1.52, 1.54), (0.0, 0.0, 1.40), lens=66.0)
    scene.render.filepath = bust_path
    bpy.ops.render.render(write_still=True)
    return full_path, bust_path


def main():
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    glb_out = os.path.join(repo_root, "assets", "characters", "player_soldier.glb")
    preview_out = os.path.join(repo_root, "docs", "player_character_preview.png")

    clear_scene()
    enable_mpfb()

    HumanService = dynamic_import("mpfb.services.humanservice", "HumanService")
    AssetService = dynamic_import("mpfb.services.assetservice", "AssetService")
    ExportService = dynamic_import("mpfb.services.exportservice", "ExportService")
    ObjectService = dynamic_import("mpfb.services.objectservice", "ObjectService")
    TargetService = dynamic_import("mpfb.services.targetservice", "TargetService")

    print("[build-char] Creating athletic adult male base mesh...")
    basemesh = HumanService.create_human()
    set_macro_targets(basemesh, TargetService)

    skin_path = AssetService.find_asset_absolute_path("middleage_caucasian_male.mhmat", asset_subdir="skins")
    if not skin_path:
        raise RuntimeError("Missing middleage_caucasian_male.mhmat in MPFB data dir")
    HumanService.set_character_skin(skin_path, basemesh, skin_type="GAMEENGINE")
    tint_material_albedo(basemesh, (0.88, 0.78, 0.70), roughness=0.62, metallic=0.0)

    HumanService.add_builtin_rig(basemesh, "game_engine")

    assets = [
        ("eyes",     "low-poly.mhclo",               "Eyes",     (1.0, 1.0, 1.0),  0.12, 0.0, 0.6, 0.0),
        ("eyebrows", "eyebrow001.mhclo",             "Eyebrows", (0.22, 0.19, 0.16), 0.88, 0.0, 0.0, 0.0),
        ("hair",     "short02.mhclo",                "Hair",     (0.18, 0.16, 0.14), 0.86, 0.0, 0.0, 0.0),
        ("clothes",  "toigo_fisherman_sweater.mhclo","Clothes",  (0.22, 0.28, 0.17), 0.92, 0.0, 0.0, 0.65),
        ("clothes",  "cortu_cargo_pants.mhclo",      "Clothes",  (0.72, 0.75, 0.68), 0.88, 0.0, 0.0, 0.0),
        ("clothes",  "toigo_ankle_boots_male.mhclo", "Clothes",  (0.22, 0.21, 0.19), 0.54, 0.08, 0.0, 0.0),
        ("clothes",  "toigo_gloves_short.mhclo",     "Clothes",  (0.20, 0.22, 0.18), 0.72, 0.06, 0.0, 0.0),
        ("clothes",  "mrgreaterthan_m1_helmet.mhclo","Clothes",  (0.78, 0.82, 0.74), 0.66, 0.18, 0.0, 0.0),
    ]

    for subdir, fname, atype, tint, rough, metal, coat, desat in assets:
        path = AssetService.find_asset_absolute_path(fname, asset_subdir=subdir)
        if not path:
            print(f"[build-char] WARNING: asset not found: {subdir}/{fname}")
            continue
        obj = HumanService.add_mhclo_asset(path, basemesh, asset_type=atype, material_type="GAMEENGINE")
        tint_material_albedo(obj, tint, roughness=rough, metallic=metal, coat=coat, desaturate=desat)
        print(f"[build-char] Added {atype}: {fname}")

    export_root = ExportService.create_character_copy(basemesh, name_suffix="_export")
    export_basemesh = ObjectService.find_object_of_type_amongst_nearest_relatives(export_root, "Basemesh")
    ExportService.bake_modifiers_remove_helpers(
        export_basemesh,
        bake_masks=True,
        bake_subdiv=False,
        remove_helpers=True,
        also_proxy=True,
    )

    orig_objs = [basemesh] + list(ObjectService.get_list_of_children(basemesh))
    orig_rig = ObjectService.find_object_of_type_amongst_nearest_relatives(basemesh, "Skeleton")
    if orig_rig and orig_rig not in orig_objs:
        orig_objs.append(orig_rig)
        orig_objs.extend(ObjectService.get_list_of_children(orig_rig))
    for o in set(orig_objs):
        if o and o.name in bpy.data.objects:
            bpy.data.objects.remove(o, do_unlink=True)

    export_rig = export_root if export_root.type == "ARMATURE" else ObjectService.find_object_of_type_amongst_nearest_relatives(export_root, "Skeleton")
    export_objs = [export_rig] + [c for c in ObjectService.get_list_of_children(export_rig) if c.type == "MESH"]

    # Trim hair vertices under the M1 helmet so nothing pokes through the netting
    hair_obj = next((o for o in export_objs if "short02" in o.name.lower()), None)
    helmet_obj = next((o for o in export_objs if "helmet" in o.name.lower()), None)
    trim_hair_under_helmet(hair_obj, helmet_obj)

    # Slightly expand sweater verts outward along normals so zero skin clips near armpits/chest
    sweater_obj = next((o for o in export_objs if "sweater" in o.name.lower()), None)
    if sweater_obj:
        for v in sweater_obj.data.vertices:
            v.co += v.normal * 0.004
        sweater_obj.data.update()

    # Add snug ballistic plate carrier vest, mag pouches, shoulder straps & dark tactical belt
    vest = build_tactical_plate_carrier(export_rig, sweater_obj or export_basemesh)
    if vest:
        export_objs.append(vest)

    # Optimize dense M1 helmet netting while keeping body/face/pants sharp
    final_tris = optimize_polycount(export_objs)

    # Ground rig strictly at z=0
    _, min_z, max_z = ground_and_count(export_objs)
    export_rig.location.z -= min_z
    bpy.context.view_layer.update()
    print(f"[build-char] Grounded height: {max_z - min_z:.3f} m, tris: {final_tris}, bones: {len(export_rig.data.bones)}")

    # Add tactical relaxed-arms breathing idle animation
    add_breathing_idle_action(export_rig)

    # Downscale images for compact mobile GLB
    downscale_packed_images()

    bpy.ops.object.select_all(action="DESELECT")
    for o in export_objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = export_rig

    os.makedirs(os.path.dirname(glb_out), exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=glb_out,
        export_format="GLB",
        use_selection=True,
        export_apply=False,
        export_yup=True,
        export_skins=True,
        export_all_influences=False,
        export_animations=True,
        export_animation_mode="NLA_TRACKS",
        export_nla_strips=True,
        export_def_bones=True,
        export_image_format="AUTO",
        export_materials="EXPORT",
        export_texcoords=True,
        export_normals=True,
        export_tangents=False,
    )
    print(f"[build-char] Exported GLB: {glb_out} ({os.path.getsize(glb_out)} bytes)")

    full_path, bust_path = render_preview(preview_out)
    print(f"[build-char] Rendered previews: {full_path}, {bust_path}")


if __name__ == "__main__":
    main()
