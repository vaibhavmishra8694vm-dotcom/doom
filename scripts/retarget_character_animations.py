#!/usr/bin/env python3
"""
Retargets verified CC0 1.0 locomotion & jump animations from Quaternius Universal
Animation Library (AnimationLibrary.glb) onto assets/characters/player_soldier.glb
(53-bone MakeHuman game_engine rig) and embeds the clips directly into the GLB.

Zero external Python dependencies (uses only stdlib).

Usage:
  python3 scripts/retarget_character_animations.py \
      --src /path/to/AnimationLibrary.glb \
      --target assets/characters/player_soldier.glb \
      --copy-to app/src/main/assets/characters/player_soldier.glb
"""

import argparse
import json
import math
import shutil
import struct
import sys


# Exact 1:1 mapping: Quaternius UAL DEF-* bones -> MakeHuman game_engine bones
BONE_MAP = {
    "root": "Root",
    "DEF-hips": "pelvis",
    "DEF-spine.001": "spine_01",
    "DEF-spine.002": "spine_02",
    "DEF-spine.003": "spine_03",
    "DEF-neck": "neck_01",
    "DEF-head": "head",
    "DEF-shoulder.L": "clavicle_l",
    "DEF-upper_arm.L": "upperarm_l",
    "DEF-forearm.L": "lowerarm_l",
    "DEF-hand.L": "hand_l",
    "DEF-f_index.01.L": "index_01_l",
    "DEF-f_index.02.L": "index_02_l",
    "DEF-f_index.03.L": "index_03_l",
    "DEF-f_middle.01.L": "middle_01_l",
    "DEF-f_middle.02.L": "middle_02_l",
    "DEF-f_middle.03.L": "middle_03_l",
    "DEF-f_pinky.01.L": "pinky_01_l",
    "DEF-f_pinky.02.L": "pinky_02_l",
    "DEF-f_pinky.03.L": "pinky_03_l",
    "DEF-f_ring.01.L": "ring_01_l",
    "DEF-f_ring.02.L": "ring_02_l",
    "DEF-f_ring.03.L": "ring_03_l",
    "DEF-thumb.01.L": "thumb_01_l",
    "DEF-thumb.02.L": "thumb_02_l",
    "DEF-thumb.03.L": "thumb_03_l",
    "DEF-shoulder.R": "clavicle_r",
    "DEF-upper_arm.R": "upperarm_r",
    "DEF-forearm.R": "lowerarm_r",
    "DEF-hand.R": "hand_r",
    "DEF-f_index.01.R": "index_01_r",
    "DEF-f_index.02.R": "index_02_r",
    "DEF-f_index.03.R": "index_03_r",
    "DEF-f_middle.01.R": "middle_01_r",
    "DEF-f_middle.02.R": "middle_02_r",
    "DEF-f_middle.03.R": "middle_03_r",
    "DEF-f_pinky.01.R": "pinky_01_r",
    "DEF-f_pinky.02.R": "pinky_02_r",
    "DEF-f_pinky.03.R": "pinky_03_r",
    "DEF-f_ring.01.R": "ring_01_r",
    "DEF-f_ring.02.R": "ring_02_r",
    "DEF-f_ring.03.R": "ring_03_r",
    "DEF-thumb.01.R": "thumb_01_r",
    "DEF-thumb.02.R": "thumb_02_r",
    "DEF-thumb.03.R": "thumb_03_r",
    "DEF-thigh.L": "thigh_l",
    "DEF-shin.L": "calf_l",
    "DEF-foot.L": "foot_l",
    "DEF-toe.L": "ball_l",
    "DEF-thigh.R": "thigh_r",
    "DEF-shin.R": "calf_r",
    "DEF-foot.R": "foot_r",
    "DEF-toe.R": "ball_r",
}

# Primary child used to compute each bone's anatomical direction vector
DIRECTION_CHILD = {
    "pelvis": "spine_01",
    "spine_01": "spine_02",
    "spine_02": "spine_03",
    "spine_03": "neck_01",
    "neck_01": "head",
    "clavicle_l": "upperarm_l",
    "upperarm_l": "lowerarm_l",
    "lowerarm_l": "hand_l",
    "hand_l": "middle_01_l",
    "clavicle_r": "upperarm_r",
    "upperarm_r": "lowerarm_r",
    "lowerarm_r": "hand_r",
    "hand_r": "middle_01_r",
    "thigh_l": "calf_l",
    "calf_l": "foot_l",
    "foot_l": "ball_l",
    "thigh_r": "calf_r",
    "calf_r": "foot_r",
    "foot_r": "ball_r",
}
for side in ("l", "r"):
    for f in ("index", "middle", "pinky", "ring", "thumb"):
        DIRECTION_CHILD[f"{f}_01_{side}"] = f"{f}_02_{side}"
        DIRECTION_CHILD[f"{f}_02_{side}"] = f"{f}_03_{side}"

# (source_name, target_name, t_start, t_end_or_None, ground_feet)
CLIP_SPECS = [
    ("Walk_Loop", "walk", 0.0, None, True),
    ("Jog_Fwd_Loop", "run", 0.0, None, True),
    ("Sprint_Loop", "sprint", 0.0, None, True),
    ("Jump_Start", "jump_start", 0.0, 0.34, False),
    ("Jump_Loop", "fall", 0.0, None, False),
    ("Jump_Land", "land", 0.0, 0.76, True),
]


def v_sub(a, b):
    return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]


def v_add(a, b):
    return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]


def v_dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def v_cross(a, b):
    return [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]


def v_len(a):
    return math.sqrt(v_dot(a, a))


def v_norm(a):
    l = v_len(a)
    return [a[0] / l, a[1] / l, a[2] / l] if l > 1e-8 else [0.0, 1.0, 0.0]


def q_norm(q):
    l = math.sqrt(sum(x * x for x in q))
    if l < 1e-8:
        return [0.0, 0.0, 0.0, 1.0]
    return [x / l for x in q]


def q_conj(q):
    return [-q[0], -q[1], -q[2], q[3]]


def q_mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return [
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ]


def q_rot(q, v):
    x, y, z, w = q
    t = [2.0 * (y * v[2] - z * v[1]), 2.0 * (z * v[0] - x * v[2]), 2.0 * (x * v[1] - y * v[0])]
    return [
        v[0] + w * t[0] + (y * t[2] - z * t[1]),
        v[1] + w * t[1] + (z * t[0] - x * t[2]),
        v[2] + w * t[2] + (x * t[1] - y * t[0]),
    ]


def q_slerp(a, b, t):
    a = q_norm(a)
    b = q_norm(b)
    d = sum(a[i] * b[i] for i in range(4))
    if d < 0.0:
        d = -d
        b = [-x for x in b]
    if d > 0.9995:
        return q_norm([a[i] + (b[i] - a[i]) * t for i in range(4)])
    theta0 = math.acos(max(-1.0, min(1.0, d)))
    theta = theta0 * t
    s0 = math.cos(theta) - d * math.sin(theta) / max(math.sin(theta0), 1e-6)
    s1 = math.sin(theta) / max(math.sin(theta0), 1e-6)
    return q_norm([s0 * a[i] + s1 * b[i] for i in range(4)])


def q_from_two_vecs(u, v):
    u = v_norm(u)
    v = v_norm(v)
    d = v_dot(u, v)
    if d < -0.99999:
        ortho = v_cross([1.0, 0.0, 0.0], u)
        if v_len(ortho) < 1e-4:
            ortho = v_cross([0.0, 1.0, 0.0], u)
        ortho = v_norm(ortho)
        return [ortho[0], ortho[1], ortho[2], 0.0]
    c = v_cross(u, v)
    return q_norm([c[0], c[1], c[2], 1.0 + d])


def q_align_hemisphere(q, ref):
    if sum(q[i] * ref[i] for i in range(4)) < 0.0:
        return [-x for x in q]
    return q


def read_glb(path):
    with open(path, "rb") as f:
        magic, ver, _ = struct.unpack("<III", f.read(12))
        if magic != 0x46546C67 or ver != 2:
            raise ValueError(f"{path}: not a valid GLB v2 file")
        clen, ctype = struct.unpack("<II", f.read(8))
        assert ctype == 0x4E4F534A
        j = json.loads(f.read(clen))
        blen, btype = struct.unpack("<II", f.read(8))
        assert btype == 0x004E4942
        b = bytearray(f.read(blen))
    return j, b


def write_glb(path, j, b):
    j_bytes = json.dumps(j, separators=(",", ":")).encode("utf-8")
    while len(j_bytes) % 4 != 0:
        j_bytes += b" "
    while len(b) % 4 != 0:
        b.append(0)
    total_len = 12 + 8 + len(j_bytes) + 8 + len(b)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, total_len))
        f.write(struct.pack("<II", len(j_bytes), 0x4E4F534A))
        f.write(j_bytes)
        f.write(struct.pack("<II", len(b), 0x004E4942))
        f.write(b)


def read_accessor(j, b, idx):
    acc = j["accessors"][idx]
    bv = j["bufferViews"][acc["bufferView"]]
    off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    cnt = acc["count"]
    ctype = acc["componentType"]
    ncomp = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}[acc["type"]]
    fc, fs = {5126: ("f", 4), 5123: ("H", 2), 5121: ("B", 1), 5125: ("I", 4)}[ctype]
    stride = bv.get("byteStride", ncomp * fs)
    out = []
    for i in range(cnt):
        vals = struct.unpack_from(f"<{ncomp}{fc}", b, off + i * stride)
        if ctype == 5121 and acc.get("normalized"):
            vals = tuple(v / 255.0 for v in vals)
        elif ctype == 5123 and acc.get("normalized"):
            vals = tuple(v / 65535.0 for v in vals)
        out.append(vals[0] if ncomp == 1 else list(vals))
    return out


def build_parents(nodes):
    parents = [None] * len(nodes)
    for i, nd in enumerate(nodes):
        for c in nd.get("children", []):
            parents[c] = i
    return parents


def compute_globals(nodes, parents, local_t, local_r):
    cache = {}

    def get(i):
        if i in cache:
            return cache[i]
        t = local_t[i]
        r = local_r[i]
        p = parents[i]
        if p is not None:
            pt, pr = get(p)
            gt = v_add(pt, q_rot(pr, t))
            gr = q_norm(q_mul(pr, r))
        else:
            gt, gr = list(t), list(r)
        cache[i] = (gt, gr)
        return cache[i]

    return [get(i) for i in range(len(nodes))]


def sample_anim_channel(times, values, t, is_quat):
    if len(times) == 1 or t <= times[0]:
        return list(values[0])
    if t >= times[-1]:
        return list(values[-1])
    lo, hi = 0, len(times) - 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if times[mid] <= t:
            lo = mid
        else:
            hi = mid
    u = (t - times[lo]) / max(times[hi] - times[lo], 1e-6)
    if is_quat:
        return q_slerp(values[lo], values[hi], u)
    return [values[lo][k] + (values[hi][k] - values[lo][k]) * u for k in range(3)]


def extract_clip_tracks(j, b, anim_name):
    anim = next(a for a in j["animations"] if a.get("name") == anim_name)
    tracks = {}
    dur = 0.0
    for ch in anim["channels"]:
        samp = anim["samplers"][ch["sampler"]]
        ts = read_accessor(j, b, samp["input"])
        vs = read_accessor(j, b, samp["output"])
        if ts:
            dur = max(dur, ts[-1])
        ni = ch["target"]["node"]
        path = ch["target"]["path"]
        tracks.setdefault(ni, {})[path] = (ts, vs)
    return dur, tracks


def append_f32_accessor(j, b, values, acc_type):
    while len(b) % 4 != 0:
        b.append(0)
    byte_off = len(b)
    if acc_type == "SCALAR":
        ncomp = 1
        for v in values:
            b.extend(struct.pack("<f", v))
        mn = [min(values)]
        mx = [max(values)]
    else:
        ncomp = {"VEC3": 3, "VEC4": 4}[acc_type]
        for v in values:
            b.extend(struct.pack(f"<{ncomp}f", *v))
        mn = [min(v[k] for v in values) for k in range(ncomp)]
        mx = [max(v[k] for v in values) for k in range(ncomp)]
    byte_len = len(b) - byte_off
    bv_idx = len(j["bufferViews"])
    j["bufferViews"].append({"buffer": 0, "byteOffset": byte_off, "byteLength": byte_len})
    acc_idx = len(j["accessors"])
    acc = {
        "bufferView": bv_idx,
        "componentType": 5126,
        "count": len(values),
        "type": acc_type,
        "min": mn,
        "max": mx,
    }
    j["accessors"].append(acc)
    return acc_idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--target", required=True)
    ap.add_argument("--copy-to", default=None)
    ap.add_argument("--remove-existing", action="store_true", help="Replace existing clips with matching names")
    args = ap.parse_args()

    sj, sb = read_glb(args.src)
    tj, tb = read_glb(args.target)

    s_nodes = sj["nodes"]
    t_nodes = tj["nodes"]
    s_parents = build_parents(s_nodes)
    t_parents = build_parents(t_nodes)
    s_name_to_idx = {nd.get("name"): i for i, nd in enumerate(s_nodes) if nd.get("name")}
    t_name_to_idx = {nd.get("name"): i for i, nd in enumerate(t_nodes) if nd.get("name")}

    # Verify full 53-bone map
    inv_map = {tname: sname for sname, tname in BONE_MAP.items()}
    for sname, tname in BONE_MAP.items():
        if sname not in s_name_to_idx:
            raise ValueError(f"Missing source bone: {sname}")
        if tname not in t_name_to_idx:
            raise ValueError(f"Missing target bone: {tname}")

    # Source rest pose = A_TPose frame 0
    _, tpose_tracks = extract_clip_tracks(sj, sb, "A_TPose")
    s_rest_t = [list(nd.get("translation", [0.0, 0.0, 0.0])) for nd in s_nodes]
    s_rest_r = [q_norm(nd.get("rotation", [0.0, 0.0, 0.0, 1.0])) for nd in s_nodes]
    for ni, paths in tpose_tracks.items():
        if "translation" in paths:
            s_rest_t[ni] = list(paths["translation"][1][0])
        if "rotation" in paths:
            s_rest_r[ni] = q_norm(paths["rotation"][1][0])
    s_rest_glob = compute_globals(s_nodes, s_parents, s_rest_t, s_rest_r)

    # Target rest pose = node transforms (= inverse(IBM) for player_soldier.glb)
    t_rest_t = [list(nd.get("translation", [0.0, 0.0, 0.0])) for nd in t_nodes]
    t_rest_r = [q_norm(nd.get("rotation", [0.0, 0.0, 0.0, 1.0])) for nd in t_nodes]
    t_rest_glob = compute_globals(t_nodes, t_parents, t_rest_t, t_rest_r)

    # Compute virtual-T-pose global rotation for each target bone so that target bone
    # directions match A_TPose (prevents arms clipping into ribs when retargeting from T-pose
    # onto a relaxed A-pose character!).
    t_virtual_r = {}
    for sname, tname in BONE_MAP.items():
        ti = t_name_to_idx[tname]
        si = s_name_to_idx[sname]
        _, t_gr = t_rest_glob[ti]
        if tname == "Root":
            t_virtual_r[ti] = t_gr
        elif tname in DIRECTION_CHILD:
            child_tname = DIRECTION_CHILD[tname]
            child_sname = inv_map[child_tname]
            child_ti = t_name_to_idx[child_tname]
            child_si = s_name_to_idx[child_sname]
            t_dir = v_sub(t_rest_glob[child_ti][0], t_rest_glob[ti][0])
            s_dir = v_sub(s_rest_glob[child_si][0], s_rest_glob[si][0])
            if v_len(t_dir) > 1e-4 and v_len(s_dir) > 1e-4:
                swing = q_from_two_vecs(t_dir, s_dir)
                t_virtual_r[ti] = q_norm(q_mul(swing, t_gr))
            else:
                t_virtual_r[ti] = t_gr
        else:
            # Leaf bone (head, ball_l/r, fingertips): inherit parent's swing offset
            p = t_parents[ti]
            if p is not None and p in t_virtual_r:
                p_swing = q_mul(t_virtual_r[p], q_conj(t_rest_glob[p][1]))
                t_virtual_r[ti] = q_norm(q_mul(p_swing, t_gr))
            else:
                t_virtual_r[ti] = t_gr

    # Leg-length scale factor for pelvis vertical bob
    src_hip_y = s_rest_glob[s_name_to_idx["DEF-hips"]][0][1]
    tgt_hip_y = t_rest_glob[t_name_to_idx["pelvis"]][0][1]
    hip_scale = tgt_hip_y / max(src_hip_y, 0.1)
    tgt_rest_ball_y = 0.5 * (
        t_rest_glob[t_name_to_idx["ball_l"]][0][1]
        + t_rest_glob[t_name_to_idx["ball_r"]][0][1]
    )
    print(f"Rig scale: src_hip_y={src_hip_y:.3f} tgt_hip_y={tgt_hip_y:.3f} hip_scale={hip_scale:.3f} rest_ball_y={tgt_rest_ball_y:.3f}")

    # Preserve existing idle clip; optionally replace previously added clips
    new_names = {spec[1] for spec in CLIP_SPECS}
    existing_anims = tj.get("animations", [])
    kept_anims = [a for a in existing_anims if a.get("name") not in new_names]
    print(f"Keeping existing animations: {[a.get('name') for a in kept_anims]}")

    # Retarget order (topological: parents before children)
    target_joint_names = list(BONE_MAP.values())
    depth_cache = {}

    def node_depth(ni):
        if ni in depth_cache:
            return depth_cache[ni]
        p = t_parents[ni]
        d = 0 if p is None else node_depth(p) + 1
        depth_cache[ni] = d
        return d

    sorted_bones = sorted(BONE_MAP.items(), key=lambda kv: node_depth(t_name_to_idx[kv[1]]))

    t_root_idx = t_name_to_idx["Root"]
    t_pelvis_idx = t_name_to_idx["pelvis"]
    t_pelvis_rest_t = t_rest_t[t_pelvis_idx]
    s_hip_idx = s_name_to_idx["DEF-hips"]
    s_hip_tpose_z = s_rest_t[s_hip_idx][2]  # local +Z is world +Y under root (-90 deg X)
    t_ball_l_idx = t_name_to_idx["ball_l"]
    t_ball_r_idx = t_name_to_idx["ball_r"]
    t_foot_l_idx = t_name_to_idx["foot_l"]
    t_foot_r_idx = t_name_to_idx["foot_r"]

    # Mesh scale factor in Rust (TARGET_HEIGHT=1.05 / model_height)
    # Approximate rest height via head + 0.16
    approx_height = t_rest_glob[t_name_to_idx["head"]][0][1] + 0.16
    world_scale = 1.05 / approx_height

    # Pre-check source root-vs-world orientation
    report = []
    for src_name, dst_name, t_start, t_end, ground_feet in CLIP_SPECS:
        dur, tracks = extract_clip_tracks(sj, sb, src_name)
        end_t = dur if t_end is None else min(dur, t_end)
        # Sample at 30 Hz
        fps = 30.0
        n_frames = max(2, int(round((end_t - t_start) * fps)) + 1)
        out_times = [round((end_t - t_start) * i / (n_frames - 1), 6) for i in range(n_frames)]

        rot_keys = {t_name_to_idx[tname]: [] for _, tname in sorted_bones if tname != "Root"}
        pelvis_t_keys = []
        min_foot_y = float("inf")
        foot_l_z_vals = []
        foot_r_z_vals = []
        frame_globals = []

        for ot in out_times:
            st = t_start + ot
            # Sample source local pose at time st
            cur_st = [list(x) for x in s_rest_t]
            cur_sr = [list(x) for x in s_rest_r]
            for ni, paths in tracks.items():
                if "translation" in paths:
                    cur_st[ni] = sample_anim_channel(paths["translation"][0], paths["translation"][1], st, False)
                if "rotation" in paths:
                    cur_sr[ni] = sample_anim_channel(paths["rotation"][0], paths["rotation"][1], st, True)
            # Zero horizontal root motion on source root node
            cur_st[s_name_to_idx["root"]] = list(s_rest_t[s_name_to_idx["root"]])
            cur_sr[s_name_to_idx["root"]] = list(s_rest_r[s_name_to_idx["root"]])
            s_glob = compute_globals(s_nodes, s_parents, cur_st, cur_sr)

            # Target animated global rotations & local transforms
            t_glob_r = {t_root_idx: t_rest_glob[t_root_idx][1]}
            cur_tt = [list(x) for x in t_rest_t]
            cur_tr = [list(x) for x in t_rest_r]

            # Pelvis vertical delta only (zero horizontal X/Y drift in Root's local frame)
            hip_dz = (cur_st[s_hip_idx][2] - s_hip_tpose_z) * hip_scale
            cur_tt[t_pelvis_idx] = [t_pelvis_rest_t[0], t_pelvis_rest_t[1], t_pelvis_rest_t[2] + hip_dz]

            for sname, tname in sorted_bones:
                if tname == "Root":
                    continue
                si = s_name_to_idx[sname]
                ti = t_name_to_idx[tname]
                _, s_gr = s_glob[si]
                _, s_tr = s_rest_glob[si]
                delta = q_mul(s_gr, q_conj(s_tr))
                target_gr = q_norm(q_mul(delta, t_virtual_r[ti]))
                t_glob_r[ti] = target_gr
                pi = t_parents[ti]
                parent_gr = t_glob_r[pi] if pi in t_glob_r else t_rest_glob[pi][1]
                local_r = q_norm(q_mul(q_conj(parent_gr), target_gr))
                if rot_keys[ti]:
                    local_r = q_align_hemisphere(local_r, rot_keys[ti][-1])
                cur_tr[ti] = local_r
                rot_keys[ti].append(local_r)

            pelvis_t_keys.append(list(cur_tt[t_pelvis_idx]))
            t_glob = compute_globals(t_nodes, t_parents, cur_tt, cur_tr)
            frame_globals.append(t_glob)
            fy = min(
                t_glob[t_ball_l_idx][0][1],
                t_glob[t_ball_r_idx][0][1],
                t_glob[t_foot_l_idx][0][1] - 0.06,
                t_glob[t_foot_r_idx][0][1] - 0.06,
            )
            min_foot_y = min(min_foot_y, fy)
            foot_l_z_vals.append(t_glob[t_ball_l_idx][0][2])
            foot_r_z_vals.append(t_glob[t_ball_r_idx][0][2])

        # Ground correction for grounded clips (keeps boot sole touching y=0.0)
        y_bias = 0.0
        if ground_feet:
            y_bias = tgt_rest_ball_y - min_foot_y
            for k in pelvis_t_keys:
                k[2] += y_bias

        # Estimate natural locomotion speed from foot swing span (2 half-strides per cycle)
        stride_l = max(foot_l_z_vals) - min(foot_l_z_vals)
        stride_r = max(foot_r_z_vals) - min(foot_r_z_vals)
        clip_dur = out_times[-1]
        est_speed_model = (stride_l + stride_r) / max(clip_dur, 0.1)
        est_speed_world = est_speed_model * world_scale
        print(
            f"  {src_name:14s} -> {dst_name:11s}  frames={n_frames:2d} dur={clip_dur:.3f}s "
            f"min_fy={min_foot_y:.3f} y_bias={y_bias:+.3f} stride_w={est_speed_world:.2f} u/s"
        )

        # Build glTF animation entry
        time_acc = append_f32_accessor(tj, tb, out_times, "SCALAR")
        samplers = []
        channels = []

        # Pelvis translation track (vertical bob only)
        pt_acc = append_f32_accessor(tj, tb, pelvis_t_keys, "VEC3")
        s_idx = len(samplers)
        samplers.append({"input": time_acc, "interpolation": "LINEAR", "output": pt_acc})
        channels.append({"sampler": s_idx, "target": {"node": t_pelvis_idx, "path": "translation"}})

        # Bone rotation tracks
        for ti, qlist in rot_keys.items():
            r_acc = append_f32_accessor(tj, tb, qlist, "VEC4")
            s_idx = len(samplers)
            samplers.append({"input": time_acc, "interpolation": "LINEAR", "output": r_acc})
            channels.append({"sampler": s_idx, "target": {"node": ti, "path": "rotation"}})

        kept_anims.append({"name": dst_name, "samplers": samplers, "channels": channels})
        report.append((dst_name, clip_dur, est_speed_world, min_foot_y, y_bias))

    tj["animations"] = kept_anims
    tj["buffers"][0]["byteLength"] = len(tb)

    write_glb(args.target, tj, tb)
    if args.copy_to:
        shutil.copyfile(args.target, args.copy_to)
        print(f"Copied updated GLB to {args.copy_to}")

    import os
    print(f"Wrote {args.target}: {os.path.getsize(args.target):,} bytes, animations={[a['name'] for a in kept_anims]}")


if __name__ == "__main__":
    main()
