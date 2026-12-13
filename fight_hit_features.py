from collections import deque
from pathlib import Path
import csv
import numpy as np
import pandas as pd
import cv2
import joblib
from ultralytics import YOLO


SKELETON_EDGES = [
    (5, 6),
    (5, 7), (7, 9),
    (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15),
    (12, 14), (14, 16),
]

FACE_KEYPOINT_INDICES = {1, 2, 3, 4}
ARM_KEYPOINT_INDICES = {7, 8, 9, 10}

ARM_CONF_THRESH = 0.52
NOSE_CONF_THRESH = 0.55
GLOVE_EXTEND_RATIO = 0.35
GLOVE_MAX_EXTEND_SCALE = 0.42

FEATURE_COLUMNS = [
    "speed_norm",
    "approach_norm",
    "d_guard_norm",
    "d_target_norm",
]

MAX_SPEED_NORM = 80.0
MAX_APPROACH_NORM = 80.0


class PointGapBridge:
    def __init__(self, max_gap_steps: int = 2, decay: float = 0.85):
        self.max_gap_steps = max_gap_steps
        self.decay = decay
        self.state = {}

    def reset_fighter(self, fighter_id: str):
        self.state.pop(fighter_id, None)

    def update_point(self, fighter_id: str, slot: str, pt):
        fighter_slots = self.state.setdefault(fighter_id, {})
        entry = fighter_slots.get(slot)

        if pt is not None:
            arr = np.asarray(pt, dtype=np.float32).copy()
            fighter_slots[slot] = {"pt": arr, "age": 0}
            return arr

        if entry is not None and entry["age"] < self.max_gap_steps:
            entry["age"] += 1
            bridged = (entry["pt"] * self.decay + entry["pt"] * (1.0 - self.decay)).astype(np.float32)
            entry["pt"] = bridged
            return bridged

        fighter_slots.pop(slot, None)
        return None

    def bridge_points_list(self, fighter_id: str, slot_prefix: str, pts: list):
        fighter_slots = self.state.setdefault(fighter_id, {})
        if pts:
            arr = np.mean(np.asarray(pts, dtype=np.float32), axis=0).astype(np.float32)
            fighter_slots[slot_prefix] = {"pt": arr, "age": 0}
            return list(pts)

        entry = fighter_slots.get(slot_prefix)
        if entry is not None and entry["age"] < self.max_gap_steps:
            entry["age"] += 1
            return [entry["pt"].copy()]

        fighter_slots.pop(slot_prefix, None)
        return []


def smooth_kinematics(history_deque: deque, raw_speed: float, raw_approach: float, window: int = 3):
    history_deque.append((float(raw_speed), float(raw_approach)))
    while len(history_deque) > window:
        history_deque.popleft()

    speeds = [s for s, _ in history_deque]
    approaches = [a for _, a in history_deque]

    smooth_s = float(np.median(speeds))
    smooth_a = float(np.median(approaches))
    return round(smooth_s, 3), round(smooth_a, 3)


def get_valid_point(kpts_xy, kpts_conf, idx, conf_thresh=0.40, frame_shape=None):
    if kpts_xy is None or len(kpts_xy) <= idx:
        return None
    x, y = float(kpts_xy[idx][0]), float(kpts_xy[idx][1])
    c = float(kpts_conf[idx]) if kpts_conf is not None and len(kpts_conf) > idx else 1.0
    if not np.isfinite(x) or not np.isfinite(y) or not np.isfinite(c):
        return None
    eff_thresh = ARM_CONF_THRESH if idx in ARM_KEYPOINT_INDICES else conf_thresh
    if c < eff_thresh or x <= 0.0 or y <= 0.0:
        return None
    if frame_shape is not None:
        h, w = frame_shape[:2]
        if x < 2.0 or x > (w - 2.0) or y < 2.0 or y > (h - 2.0):
            return None
    return np.array([x, y], dtype=np.float32)


def get_arm_glove_points(
    kpts_xy,
    kpts_conf,
    conf_thresh=0.40,
    frame_shape=None,
    extend_ratio=GLOVE_EXTEND_RATIO,
    max_extend_px=None,
):
    arms = {"left": (7, 9), "right": (8, 10)}
    result = {"left": None, "right": None}

    for side, (elbow_idx, wrist_idx) in arms.items():
        wrist = get_valid_point(kpts_xy, kpts_conf, wrist_idx, conf_thresh=conf_thresh, frame_shape=frame_shape)
        if wrist is None:
            continue
        elbow = get_valid_point(kpts_xy, kpts_conf, elbow_idx, conf_thresh=conf_thresh, frame_shape=frame_shape)
        if elbow is not None:
            vec = wrist - elbow
            norm = float(np.linalg.norm(vec))
            if norm > 5.0:
                ext_len = norm * extend_ratio
                if max_extend_px is not None and max_extend_px > 0.0:
                    ext_len = min(ext_len, float(max_extend_px))
                fist = wrist + vec * (ext_len / norm)
                if frame_shape is not None:
                    h, w = frame_shape[:2]
                    fist[0] = float(np.clip(fist[0], 2.0, w - 2.0))
                    fist[1] = float(np.clip(fist[1], 2.0, h - 2.0))
                result[side] = fist.astype(np.float32)
                continue
        result[side] = wrist

    return result


def get_glove_points(
    kpts_xy,
    kpts_conf,
    conf_thresh=0.40,
    frame_shape=None,
    extend_ratio=GLOVE_EXTEND_RATIO,
    max_extend_px=None,
):
    arm_map = get_arm_glove_points(
        kpts_xy,
        kpts_conf,
        conf_thresh=conf_thresh,
        frame_shape=frame_shape,
        extend_ratio=extend_ratio,
        max_extend_px=max_extend_px,
    )
    return [pt for pt in (arm_map["left"], arm_map["right"]) if pt is not None]


def draw_skeleton(frame, keypoints_xy, keypoints_conf, color=(0, 255, 255), conf_thresh=0.40, scale=None):
    if keypoints_xy is None or len(keypoints_xy) < 17:
        return

    h, w = frame.shape[:2]
    pts = {}
    for idx in range(17):
        if idx in FACE_KEYPOINT_INDICES:
            continue

        if idx == 0:
            min_c = NOSE_CONF_THRESH
        elif idx in ARM_KEYPOINT_INDICES:
            min_c = max(conf_thresh, ARM_CONF_THRESH)
        else:
            min_c = conf_thresh

        x, y = keypoints_xy[idx]
        c = float(keypoints_conf[idx]) if keypoints_conf is not None and len(keypoints_conf) > idx else 1.0
        if np.isfinite(x) and np.isfinite(y) and c >= min_c and 2.0 <= x <= (w - 2.0) and 2.0 <= y <= (h - 2.0):
            ix, iy = int(round(x)), int(round(y))
            pts[idx] = (ix, iy)
            cv2.circle(frame, (ix, iy), 4, color, -1)

    for a, b in SKELETON_EDGES:
        if a in pts and b in pts:
            cv2.line(frame, pts[a], pts[b], color, 2)

    if 5 in pts and 6 in pts:
        sx = int(round((pts[5][0] + pts[6][0]) * 0.5))
        sy = int(round((pts[5][1] + pts[6][1]) * 0.5))
        neck_y = max(2, sy - 22)
        cv2.line(frame, (sx, sy), (sx, neck_y), color, 2)
        if 0 in pts:
            cv2.line(frame, (sx, neck_y), pts[0], color, 2)

    max_ext = (scale * GLOVE_MAX_EXTEND_SCALE) if (scale is not None and scale > 0.0) else None
    for elbow_idx, wrist_idx in ((7, 9), (8, 10)):
        if wrist_idx in pts:
            wx, wy = pts[wrist_idx]
            if elbow_idx in pts:
                ex, ey = pts[elbow_idx]
                vx, vy = float(wx - ex), float(wy - ey)
                norm = float(np.hypot(vx, vy))
                if norm > 5.0:
                    ext_len = norm * GLOVE_EXTEND_RATIO
                    if max_ext is not None:
                        ext_len = min(ext_len, float(max_ext))
                    ratio = ext_len / norm
                    gx = int(round(np.clip(wx + vx * ratio, 2, w - 2)))
                    gy = int(round(np.clip(wy + vy * ratio, 2, h - 2)))
                else:
                    gx, gy = wx, wy
            else:
                gx, gy = wx, wy
            cv2.line(frame, (wx, wy), (gx, gy), color, 2)
            cv2.circle(frame, (gx, gy), 5, (255, 255, 255), 1)
            cv2.circle(frame, (gx, gy), 3, color, -1)


def person_scale(box_xyxy, kpts_xy, kpts_conf, frame_shape=None):
    ls = get_valid_point(kpts_xy, kpts_conf, 5, frame_shape=frame_shape)
    rs = get_valid_point(kpts_xy, kpts_conf, 6, frame_shape=frame_shape)
    lh = get_valid_point(kpts_xy, kpts_conf, 11, frame_shape=frame_shape)
    rh = get_valid_point(kpts_xy, kpts_conf, 12, frame_shape=frame_shape)

    scales = []
    if ls is not None and rs is not None:
        w_shoulder = float(np.linalg.norm(ls - rs))
        if w_shoulder > 15.0:
            scales.append(w_shoulder)
    if ls is not None and lh is not None:
        h_torso = float(np.linalg.norm(ls - lh))
        if h_torso > 25.0:
            scales.append(h_torso * 1.6)
    if rs is not None and rh is not None:
        h_torso = float(np.linalg.norm(rs - rh))
        if h_torso > 25.0:
            scales.append(h_torso * 1.6)

    if scales:
        return float(np.median(scales))

    x1, y1, x2, y2 = box_xyxy
    return max(float(y2 - y1) * 0.5, 40.0)


def get_guard_points(kpts_xy, kpts_conf, frame_shape=None, max_extend_px=None):
    pts = []
    for idx in (5, 6, 7, 8):
        p = get_valid_point(kpts_xy, kpts_conf, idx, frame_shape=frame_shape)
        if p is not None:
            pts.append(p)
    pts.extend(get_glove_points(kpts_xy, kpts_conf, frame_shape=frame_shape, max_extend_px=max_extend_px))
    return pts


def get_target_points(kpts_xy, kpts_conf, frame_shape=None):
    pts = []
    nose = get_valid_point(kpts_xy, kpts_conf, 0, conf_thresh=NOSE_CONF_THRESH, frame_shape=frame_shape)
    if nose is not None:
        pts.append(nose)
    for idx in (5, 6, 11, 12):
        p = get_valid_point(kpts_xy, kpts_conf, idx, frame_shape=frame_shape)
        if p is not None:
            pts.append(p)
    return pts


def min_point_to_points_dist(pt, candidates):
    if pt is None or not candidates:
        return 9.99
    dists = [float(np.linalg.norm(pt - c)) for c in candidates]
    return min(dists) if dists else 9.99


def compute_pair_features(
    att_curr,
    att_prev,
    def_curr,
    def_prev,
    dt,
    frame_shape=None,
    gap_bridge: PointGapBridge | None = None,
):
    att_id = att_curr.get("fighter_id", "ATT")
    def_id = def_curr.get("fighter_id", "DEF")

    scale = person_scale(att_curr["box"], att_curr["kpts_xy"], att_curr["kpts_conf"], frame_shape=frame_shape)
    def_scale = person_scale(def_curr["box"], def_curr["kpts_xy"], def_curr["kpts_conf"], frame_shape=frame_shape)

    raw_gloves_curr = get_arm_glove_points(
        att_curr["kpts_xy"],
        att_curr["kpts_conf"],
        frame_shape=frame_shape,
        max_extend_px=scale * GLOVE_MAX_EXTEND_SCALE,
    )
    if gap_bridge is not None:
        att_gloves_curr = {
            "left": gap_bridge.update_point(att_id, "glove_left", raw_gloves_curr.get("left")),
            "right": gap_bridge.update_point(att_id, "glove_right", raw_gloves_curr.get("right")),
        }
    else:
        att_gloves_curr = raw_gloves_curr

    def_guard = get_guard_points(
        def_curr["kpts_xy"],
        def_curr["kpts_conf"],
        frame_shape=frame_shape,
        max_extend_px=def_scale * GLOVE_MAX_EXTEND_SCALE,
    )
    def_target = get_target_points(def_curr["kpts_xy"], def_curr["kpts_conf"], frame_shape=frame_shape)
    if gap_bridge is not None:
        def_guard = gap_bridge.bridge_points_list(def_id, "guard_pts", def_guard)
        def_target = gap_bridge.bridge_points_list(def_id, "target_pts", def_target)

    speed_norm = 0.0
    approach_norm = 0.0

    def_center_curr = np.mean(def_target, axis=0) if def_target else np.array(
        [(def_curr["box"][0] + def_curr["box"][2]) * 0.5, (def_curr["box"][1] + def_curr["box"][3]) * 0.5],
        dtype=np.float32,
    )

    if att_prev is not None and dt > 1e-4:
        prev_scale = person_scale(att_prev["box"], att_prev["kpts_xy"], att_prev["kpts_conf"], frame_shape=frame_shape)
        if scale > 20.0 and prev_scale > 20.0 and max(scale / prev_scale, prev_scale / scale) < 1.8:
            ref_def = def_prev if def_prev is not None else def_curr
            def_target_prev = get_target_points(ref_def["kpts_xy"], ref_def["kpts_conf"], frame_shape=frame_shape)
            def_center_prev = np.mean(def_target_prev, axis=0) if def_target_prev else def_center_curr

            att_gloves_prev = get_arm_glove_points(
                att_prev["kpts_xy"],
                att_prev["kpts_conf"],
                frame_shape=frame_shape,
                max_extend_px=prev_scale * GLOVE_MAX_EXTEND_SCALE,
            )

            speeds = []
            approaches = []
            max_jump_px = scale * 1.35
            for side in ("left", "right"):
                p_now = att_gloves_curr.get(side)
                p_old = att_gloves_prev.get(side)
                if p_now is not None and p_old is not None:
                    disp = p_now - p_old
                    step_dist = float(np.linalg.norm(disp))
                    if step_dist > max_jump_px:
                        continue
                    v = step_dist / (scale * dt)
                    if v <= MAX_SPEED_NORM:
                        speeds.append(v)

                        d_old = float(np.linalg.norm(p_old - def_center_prev))
                        d_new = float(np.linalg.norm(p_now - def_center_curr))
                        app = float(np.clip((d_old - d_new) / (scale * dt), -MAX_APPROACH_NORM, MAX_APPROACH_NORM))
                        approaches.append(app)

            if speeds:
                speed_norm = float(np.max(speeds))
            if approaches:
                approach_norm = float(np.max(approaches))

    active_gloves = [pt for pt in (att_gloves_curr["left"], att_gloves_curr["right"]) if pt is not None]
    if active_gloves:
        d_guard_raw = min(min_point_to_points_dist(w, def_guard) for w in active_gloves) if def_guard else 9.99
        d_target_raw = min(min_point_to_points_dist(w, def_target) for w in active_gloves) if def_target else 9.99
        d_guard_norm = float(np.clip(d_guard_raw / max(scale, 1.0), 0.0, 9.99)) if def_guard else 9.99
        d_target_norm = float(np.clip(d_target_raw / max(scale, 1.0), 0.0, 9.99)) if def_target else 9.99
    else:
        d_guard_norm = 9.99
        d_target_norm = 9.99

    event_hint = "NONE"
    if speed_norm > 6.0 and d_target_norm < 0.75:
        event_hint = "CLEAN_HIT"
    elif speed_norm > 5.0 and approach_norm > 1.0 and d_guard_norm < 0.65:
        event_hint = "GUARD_HIT"

    return {
        "speed_norm": round(speed_norm, 3),
        "approach_norm": round(approach_norm, 3),
        "d_guard_norm": round(d_guard_norm, 3),
        "d_target_norm": round(d_target_norm, 3),
        "event_hint": event_hint,
    }


def load_model_bundle(bundle_path: str):
    path = Path(bundle_path)
    if not path.exists():
        print(f"Hinweis: Kein ML-Modell unter '{path}' gefunden -> nutze Heuristik.")
        return None
    try:
        bundle = joblib.load(path)
        print(f"ML-Modell erfolgreich geladen: {path}")
        return bundle
    except Exception as exc:
        print(f"Warnung: Konnte Modell '{path}' nicht laden ({exc}) -> nutze Heuristik.")
        return None


def predict_event_with_model(
    bundle,
    feats: dict,
    min_confidence: float = 0.27,
    min_guard_confidence: float = 0.20,
    max_plausible_speed: float = 22.0,
):
    if bundle is None:
        return feats["event_hint"], 0.0

    model = bundle.get("model", bundle) if isinstance(bundle, dict) else bundle
    feature_cols = bundle.get("features", FEATURE_COLUMNS) if isinstance(bundle, dict) else FEATURE_COLUMNS

    row = {col: float(feats.get(col, 0.0)) for col in feature_cols}
    X = pd.DataFrame([row], columns=feature_cols)

    speed = float(feats.get("speed_norm", 0.0))
    approach = float(feats.get("approach_norm", 0.0))
    d_target = float(feats.get("d_target_norm", 9.99))
    d_guard = float(feats.get("d_guard_norm", 9.99))

    if not np.isfinite(speed) or speed > max_plausible_speed:
        return "NONE", 0.0

    if hasattr(model, "predict_proba") and hasattr(model, "classes_"):
        probs = model.predict_proba(X)[0]
        class_to_prob = {str(cls): float(p) for cls, p in zip(model.classes_, probs)}

        p_clean = class_to_prob.get("CLEAN_HIT", 0.0)
        p_guard = class_to_prob.get("GUARD_HIT", 0.0)

        clean_plausible = (
            (speed >= 3.0)
            and (approach >= -0.5)
            and (d_target <= 0.55)
            and (d_target <= d_guard + 0.12)
        )
        guard_plausible = (
            (speed >= 2.2)
            and (approach >= 1.0)
            and (d_guard <= 0.65)
            and (d_guard < d_target)
        )

        if guard_plausible and p_guard >= min_guard_confidence and (not clean_plausible or p_guard >= p_clean):
            return "GUARD_HIT", p_guard

        if clean_plausible and p_clean >= min_confidence:
            return "CLEAN_HIT", p_clean

        return "NONE", float(class_to_prob.get("NONE", np.max(probs)))

    pred_label = str(model.predict(X)[0])
    if pred_label == "CLEAN_HIT" and not (speed >= 3.0 and approach >= -0.5 and d_target <= 0.55):
        return "NONE", 0.0
    if pred_label == "GUARD_HIT" and not (speed >= 2.2 and approach >= 1.0 and d_guard <= 0.65):
        return "NONE", 0.0
    return pred_label, 0.0


def _box_center(box):
    return np.array(
        [(float(box[0]) + float(box[2])) * 0.5, (float(box[1]) + float(box[3])) * 0.5],
        dtype=np.float32,
    )


def _pose_or_box_anchor(item):
    kpts_xy = item.get("kpts_xy")
    kpts_conf = item.get("kpts_conf")
    if kpts_xy is not None and len(kpts_xy) >= 13:
        anchor_pts = []
        for idx in (5, 6, 11, 12):
            p = get_valid_point(kpts_xy, kpts_conf, idx, conf_thresh=0.35)
            if p is not None:
                anchor_pts.append(p)
        if len(anchor_pts) >= 2:
            return np.mean(anchor_pts, axis=0).astype(np.float32)
    return _box_center(item["box"])


def select_two_fighters(results_boxes, results_kpts, prev_fighters=None, swap_margin=0.55):
    if results_boxes is None or len(results_boxes) == 0:
        return []

    boxes_xyxy = results_boxes.xyxy.cpu().numpy()
    confs = results_boxes.conf.cpu().numpy() if results_boxes.conf is not None else np.ones(len(boxes_xyxy))
    kpts_xy_all = results_kpts.xy.cpu().numpy() if results_kpts is not None and results_kpts.xy is not None else [None] * len(boxes_xyxy)
    kpts_conf_all = results_kpts.conf.cpu().numpy() if results_kpts is not None and results_kpts.conf is not None else [None] * len(boxes_xyxy)

    candidates = []
    for i in range(len(boxes_xyxy)):
        x1, y1, x2, y2 = boxes_xyxy[i]
        area = max(0.0, float(x2 - x1)) * max(0.0, float(y2 - y1))
        if area < 1500.0 or float(confs[i]) < 0.35:
            continue
        center = _box_center(boxes_xyxy[i])
        item = {
            "box": boxes_xyxy[i],
            "conf": float(confs[i]),
            "area": area,
            "cx": float(center[0]),
            "center": center,
            "kpts_xy": kpts_xy_all[i],
            "kpts_conf": kpts_conf_all[i],
        }
        item["anchor"] = _pose_or_box_anchor(item)
        candidates.append(item)

    if len(candidates) < 2:
        return []

    candidates.sort(key=lambda d: d["area"], reverse=True)
    top_two = candidates[:2]

    if prev_fighters and "A" in prev_fighters and "B" in prev_fighters:
        prev_a = prev_fighters["A"].get("smooth_anchor", prev_fighters["A"].get("anchor", _box_center(prev_fighters["A"]["box"])))
        prev_b = prev_fighters["B"].get("smooth_anchor", prev_fighters["B"].get("anchor", _box_center(prev_fighters["B"]["box"])))
        vel_a = prev_fighters["A"].get("vel_anchor", np.zeros(2, dtype=np.float32))
        vel_b = prev_fighters["B"].get("vel_anchor", np.zeros(2, dtype=np.float32))

        pred_a = prev_a + vel_a
        pred_b = prev_b + vel_b

        a0, a1 = top_two[0]["anchor"], top_two[1]["anchor"]
        cost_direct = float(np.linalg.norm(a0 - pred_a) + np.linalg.norm(a1 - pred_b))
        cost_swapped = float(np.linalg.norm(a0 - pred_b) + np.linalg.norm(a1 - pred_a))

        if cost_swapped < cost_direct * swap_margin:
            top_two[1]["fighter_id"] = "A"
            top_two[0]["fighter_id"] = "B"
            ordered = [top_two[1], top_two[0]]
        else:
            top_two[0]["fighter_id"] = "A"
            top_two[1]["fighter_id"] = "B"
            ordered = [top_two[0], top_two[1]]

        for item in ordered:
            fid = item["fighter_id"]
            old_anchor = prev_fighters[fid].get("smooth_anchor", item["anchor"])
            new_anchor = 0.75 * old_anchor + 0.25 * item["anchor"]
            raw_vel = new_anchor - old_anchor
            old_vel = prev_fighters[fid].get("vel_anchor", np.zeros(2, dtype=np.float32))
            item["smooth_anchor"] = new_anchor
            item["vel_anchor"] = 0.60 * old_vel + 0.40 * raw_vel
        return ordered

    top_two.sort(key=lambda d: d["cx"])
    top_two[0]["fighter_id"] = "A"
    top_two[1]["fighter_id"] = "B"
    for item in top_two:
        item["smooth_anchor"] = item["anchor"].copy()
        item["vel_anchor"] = np.zeros(2, dtype=np.float32)
    return top_two


def process_video(
    video_path: str,
    model_bundle_path: str,
    output_video_path: str,
    output_csv_path: str,
    yolo_model_name: str = "yolo26m-pose.pt",
    imgsz: int = 640,
    frame_step: int = 2,
    min_confidence: float = 0.27,
    min_guard_confidence: float = 0.20,
    max_plausible_speed: float = 22.0,
    hit_cooldown_sec: float = 0.60,
    warmup_sec: float = 0.25,
    smooth_window: int = 3,
    gap_bridge_steps: int = 2,
    show_window: bool = False,
):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Video konnte nicht geöffnet werden: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 1.0:
        fps = 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    Path(output_video_path).parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out_video = cv2.VideoWriter(output_video_path, fourcc, fps / max(frame_step, 1), (width, height))

    yolo_model = YOLO(yolo_model_name)
    bundle = load_model_bundle(model_bundle_path)

    prev_fighters = {}
    prev_time = None
    missing_frames = 0
    last_hit_time = {"A": -999.0, "B": -999.0}

    gap_bridge = PointGapBridge(max_gap_steps=gap_bridge_steps, decay=0.85)
    kin_history = {
        "A": deque(maxlen=max(smooth_window, 1)),
        "B": deque(maxlen=max(smooth_window, 1)),
    }

    fighter_counts = {
        "A": {"CLEAN_HIT": 0, "GUARD_HIT": 0},
        "B": {"CLEAN_HIT": 0, "GUARD_HIT": 0},
    }
    max_hit_prob_seen = 0.0
    csv_rows = []

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % max(frame_step, 1) != 0:
            frame_idx += 1
            continue

        time_sec = round(frame_idx / fps, 3)
        dt = (time_sec - prev_time) if prev_time is not None else (frame_step / fps)

        yolo_res = yolo_model.predict(frame, imgsz=imgsz, verbose=False)[0]
        fighters = select_two_fighters(yolo_res.boxes, yolo_res.keypoints, prev_fighters=prev_fighters)

        latest_fighter_event = {"A": "NONE", "B": "NONE"}

        if len(fighters) == 2:
            missing_frames = 0
            f_a = next(f for f in fighters if f["fighter_id"] == "A")
            f_b = next(f for f in fighters if f["fighter_id"] == "B")
            current_fighter_map = {"A": f_a, "B": f_b}

            scale_a = person_scale(f_a["box"], f_a["kpts_xy"], f_a["kpts_conf"], frame_shape=frame.shape)
            scale_b = person_scale(f_b["box"], f_b["kpts_xy"], f_b["kpts_conf"], frame_shape=frame.shape)

            draw_skeleton(frame, f_a["kpts_xy"], f_a["kpts_conf"], color=(255, 220, 0), conf_thresh=0.40, scale=scale_a)
            draw_skeleton(frame, f_b["kpts_xy"], f_b["kpts_conf"], color=(0, 165, 255), conf_thresh=0.40, scale=scale_b)

            for f, box_color in [(f_a, (255, 220, 0)), (f_b, (0, 165, 255))]:
                x1, y1, x2, y2 = [int(v) for v in f["box"]]
                cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
                cv2.putText(
                    frame,
                    f"Fighter {f['fighter_id']}",
                    (x1, max(y1 - 8, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    box_color,
                    2,
                )

            for att, opp in [(f_a, f_b), (f_b, f_a)]:
                att_id = att["fighter_id"]
                opp_id = opp["fighter_id"]
                raw_feats = compute_pair_features(
                    att,
                    prev_fighters.get(att_id),
                    opp,
                    prev_fighters.get(opp_id),
                    dt,
                    frame_shape=frame.shape,
                    gap_bridge=gap_bridge,
                )

                s_smooth, a_smooth = smooth_kinematics(
                    kin_history[att_id],
                    raw_feats["speed_norm"],
                    raw_feats["approach_norm"],
                    window=smooth_window,
                )
                feats = dict(raw_feats)
                feats["speed_norm"] = s_smooth
                feats["approach_norm"] = a_smooth

                pred_label, conf = predict_event_with_model(
                    bundle,
                    feats,
                    min_confidence=min_confidence,
                    min_guard_confidence=min_guard_confidence,
                    max_plausible_speed=max_plausible_speed,
                )

                if time_sec < warmup_sec:
                    pred_label, conf = "NONE", 0.0

                if pred_label in ("CLEAN_HIT", "GUARD_HIT"):
                    max_hit_prob_seen = max(max_hit_prob_seen, conf)

                emitted_label = "NONE"
                if pred_label in ("CLEAN_HIT", "GUARD_HIT") and (time_sec - last_hit_time[att_id]) >= hit_cooldown_sec:
                    fighter_counts[att_id][pred_label] += 1
                    last_hit_time[att_id] = time_sec
                    emitted_label = pred_label
                    latest_fighter_event[att_id] = f"{pred_label} ({conf:.2f})"

                    ax1, ay1, _, _ = [int(v) for v in att["box"]]
                    tag_color = (80, 255, 120) if pred_label == "CLEAN_HIT" else (0, 215, 255)
                    cv2.putText(
                        frame,
                        f"{att_id}: {pred_label} ({conf:.2f})",
                        (ax1, max(ay1 - 28, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        tag_color,
                        2,
                    )

                csv_rows.append([
                    frame_idx,
                    time_sec,
                    att_id,
                    feats["speed_norm"],
                    feats["approach_norm"],
                    feats["d_guard_norm"],
                    feats["d_target_norm"],
                    emitted_label,
                ])

            prev_fighters = current_fighter_map
        else:
            missing_frames += 1
            if missing_frames > 15:
                prev_fighters = {}
                gap_bridge.reset_fighter("A")
                gap_bridge.reset_fighter("B")

        total_clean = fighter_counts["A"]["CLEAN_HIT"] + fighter_counts["B"]["CLEAN_HIT"]
        total_guard = fighter_counts["A"]["GUARD_HIT"] + fighter_counts["B"]["GUARD_HIT"]

        cv2.rectangle(frame, (10, 10), (490, 148), (20, 20, 20), -1)
        cv2.putText(
            frame,
            f"Time: {time_sec:.2f}s | Frame: {frame_idx}",
            (20, 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            frame,
            f"A -> CLEAN: {fighter_counts['A']['CLEAN_HIT']} | GUARD: {fighter_counts['A']['GUARD_HIT']} | {latest_fighter_event['A']}",
            (20, 64),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 220, 0),
            2,
        )
        cv2.putText(
            frame,
            f"B -> CLEAN: {fighter_counts['B']['CLEAN_HIT']} | GUARD: {fighter_counts['B']['GUARD_HIT']} | {latest_fighter_event['B']}",
            (20, 94),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 165, 255),
            2,
        )
        cv2.putText(
            frame,
            f"Gesamt -> CLEAN_HIT: {total_clean} | GUARD_HIT: {total_guard}",
            (20, 126),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (80, 255, 120),
            2,
        )

        out_video.write(frame)

        if show_window:
            cv2.imshow("Fight Hit Analysis (Skeleton + ML)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        prev_time = time_sec
        frame_idx += 1

    cap.release()
    out_video.release()
    if show_window:
        cv2.destroyAllWindows()

    out_csv_file = Path(output_csv_path)
    out_csv_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "frame",
            "time_sec",
            "attacker",
            "speed_norm",
            "approach_norm",
            "d_guard_norm",
            "d_target_norm",
            "event_hint",
        ])
        writer.writerows(csv_rows)

    print(f"Fertig! Ausgabevideo gespeichert unter: {output_video_path}")
    print(f"Features gespeichert unter: {output_csv_path} ({len(csv_rows)} Zeilen)")
    print(
        f"Fighter A -> CLEAN_HIT: {fighter_counts['A']['CLEAN_HIT']}, GUARD_HIT: {fighter_counts['A']['GUARD_HIT']}"
    )
    print(
        f"Fighter B -> CLEAN_HIT: {fighter_counts['B']['CLEAN_HIT']}, GUARD_HIT: {fighter_counts['B']['GUARD_HIT']}"
    )
    print(f"Erkannte Events im Lauf -> CLEAN_HIT: {total_clean}, GUARD_HIT: {total_guard}")
    print(f"Höchste erkannte Treffer-Wahrscheinlichkeit: {max_hit_prob_seen:.3f}")


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent
    process_video(
        video_path=str(base_dir / "kampf.mp4"),
        model_bundle_path=str(base_dir / "models" / "hit_classifier.joblib"),
        output_video_path=str(base_dir / "output_ml_analyzed.mp4"),
        output_csv_path=str(base_dir / "hit_features.csv"),
        yolo_model_name="yolo26x-pose.pt",
        imgsz=960,
        frame_step=1,
        min_confidence=0.23,
        min_guard_confidence=0.20,
        max_plausible_speed=22.0,
        hit_cooldown_sec=0.60,
        warmup_sec=0.25,
        smooth_window=3,
        gap_bridge_steps=2,
        show_window=False,
    )