"""Bake the controller's reduced joint hierarchy at 60 Hz and keep the original skin."""
import json
import struct
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from fetch_animation import DEST, fetch

BONES = ("pelvis thigh_r calf_r foot_r ball_r thigh_l calf_l foot_l ball_l spine_01 "
         "spine_03 upperarm_r lowerarm_r hand_r upperarm_l lowerarm_l hand_l neck_01 Head").split()
PARENT = [-1, 0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 12, 10, 14, 15, 10, 17]
CLIPS = ["Idle_Loop", "Walk_Loop", "Jog_Fwd_Loop", "Sprint_Loop",
         "Sprint_Enter", "Sprint_Exit", "Turn90_L", "Turn90_R",
         "Jog_Left_Loop", "Jog_Right_Loop", "Jog_Bwd_Loop", "Jump_Start", "Jump_Loop", "Jump_Land"]


def bake():
    fetch()
    raw = DEST.read_bytes()
    size = struct.unpack_from("<I", raw, 12)[0]
    doc = json.loads(raw[20:20 + size])
    payload = raw[28 + size:]
    nodes = doc["nodes"]
    ids = {n["name"]: i for i, n in enumerate(nodes)}
    parents = {child: i for i, n in enumerate(nodes) for child in n.get("children", [])}

    def values(index):
        a = doc["accessors"][index]
        view = doc["bufferViews"][a["bufferView"]]
        width = {"SCALAR": 1, "VEC3": 3, "VEC4": 4}[a["type"]]
        assert a["componentType"] == 5126
        return np.ndarray((a["count"], width), "<f4", payload,
                          view.get("byteOffset", 0) + a.get("byteOffset", 0),
                          (view.get("byteStride", width * 4), 4))

    output = bytearray()
    for name in CLIPS:
        clip = next(a for a in doc["animations"] if a["name"] == name)
        end = max(values(s["input"])[-1, 0] for s in clip["samplers"])
        times = np.arange(round(float(end) * 60) + 1) / 60
        tracks = {}
        for channel in clip["channels"]:
            s = clip["samplers"][channel["sampler"]]
            assert s.get("interpolation", "LINEAR") == "LINEAR"
            t, v = values(s["input"]).ravel(), values(s["output"])
            key = channel["target"]["path"]
            if len(t) == 1:
                result = np.broadcast_to(v, (len(times), v.shape[1]))
            elif key == "rotation":
                result = Slerp(t, Rotation.from_quat(v))(times.clip(t[0], t[-1])).as_quat()
            else:
                result = np.stack([np.interp(times, t, col) for col in v.T], axis=1)
            tracks[channel["target"]["node"], key] = result

        matrices = {}

        def model(i):
            if i not in matrices:
                n = nodes[i]
                def track(k, default):
                    return tracks.get((i, k), n.get(k, default))
                local = np.tile(np.eye(4), (len(times), 1, 1))
                local[:, :3, :3] = Rotation.from_quat(track("rotation", [0, 0, 0, 1])).as_matrix() * np.asarray(track("scale", [1, 1, 1]))[..., None, :]
                local[:, :3, 3] = track("translation", [0, 0, 0])
                matrices[i] = model(parents[i]) @ local if i in parents else local
            return matrices[i]

        root = model(ids["root"])[:, :3, 3].copy()
        print(name, "travel", np.round(root[-1] - root[0], 3))
        # The mannequin faces +Z. Strip the horizontal root displacement from its skin.
        root[:, 1] = 0
        orientation = Rotation.from_matrix(model(ids["root"])[:, :3, :3])
        forward = (orientation * orientation[0].inv()).apply([0, 0, 1])
        yaw = np.unwrap(np.arctan2(forward[:, 0], forward[:, 2]))
        print("  yaw degrees", round(np.degrees(yaw[-1])))
        inv = Rotation.from_rotvec(-yaw[:, None] * [0, 1, 0])
        joints = []
        for bone in BONES:
            m = model(ids[bone])
            joints.append(np.c_[inv.apply(m[:, :3, 3] - root), (inv * Rotation.from_matrix(m[:, :3, :3])).as_quat()])
        pose = np.stack(joints, axis=1)
        output.extend(struct.pack("<I", len(times)))
        output.extend(np.c_[root, yaw, pose.reshape(len(times), -1)].astype("<f4").tobytes())
    DEST.with_name("locomotion.bin").write_bytes(output)

    # Reparent selected skin joints so runtime local transforms use the solver's hierarchy.
    for i, name in enumerate(BONES):
        node = ids[name]
        old = parents[node]
        new = ids[BONES[PARENT[i]]] if i else ids["Armature"]
        if old != new:
            nodes[old]["children"].remove(node)
            if not nodes[old]["children"]:
                del nodes[old]["children"]
            nodes[new].setdefault("children", []).append(node)
    del doc["animations"]
    # The pinned export puts mesh and bind data before its animation tracks.
    used = {skin["inverseBindMatrices"] for skin in doc["skins"]}
    for mesh in doc["meshes"]:
        for primitive in mesh["primitives"]:
            used.add(primitive["indices"])
            used.update(primitive["attributes"].values())
    assert used == set(range(len(used))) and not doc.get("images")
    doc["accessors"] = doc["accessors"][:len(used)]
    views = {a["bufferView"] for a in doc["accessors"]}
    assert views == set(range(len(views)))
    doc["bufferViews"] = doc["bufferViews"][:len(views)]
    end = max(v.get("byteOffset", 0) + v["byteLength"] for v in doc["bufferViews"])
    doc["buffers"][0]["byteLength"] = end
    payload = payload[:end] + bytes(-end % 4)
    chunk = json.dumps(doc, separators=(",", ":")).encode()
    chunk += b" " * (-len(chunk) % 4)
    header = struct.pack("<4sIIII", b"glTF", 2, 28 + len(chunk) + len(payload), len(chunk), 0x4e4f534a)
    DEST.with_name("locomotion.glb").write_bytes(header + chunk + struct.pack("<I4s", len(payload), b"BIN\0") + payload)


if __name__ == "__main__":
    bake()
