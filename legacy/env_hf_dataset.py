# env_hf_dataset.py
# HF streaming compatible env: supports either indexed dataset sampling OR streaming sampler.

import base64
import zlib
import numpy as np
from typing import List, Dict, Optional, Tuple, Any

from legacy.gd_constants import *
from legacy.gd_engine import PhysicsEngine
from legacy.gd_level_gen import LevelGenerator

GD_UNIT_SCALE = 30.0

GD_BLOCK_IDS = {1, 2, 3, 4, 5, 6, 7}
GD_SPIKE_IDS = {8, 9}


def _xor_decode(text: str, key: int) -> str:
    return "".join(chr(ord(c) ^ (key & 0xFF)) for c in text)


def _xor_decode_repeating(text: str, key_str: str) -> str:
    key_bytes = key_str.encode("utf-8")
    out = []
    for i, ch in enumerate(text):
        out.append(chr(ord(ch) ^ key_bytes[i % len(key_bytes)]))
    return "".join(out)


def _safe_int(value, default=0):
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _safe_float(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _decode_level_string(level_string: str) -> Optional[str]:
    if not level_string:
        return None

    # already decoded format
    if "|" in level_string and "_" in level_string:
        return level_string
    if ";" in level_string and "," in level_string:
        return level_string

    candidates = [level_string, level_string.replace("-", "+").replace("_", "/")]
    for candidate in candidates:
        try:
            padded = candidate + "=" * (-len(candidate) % 4)
            raw = base64.b64decode(padded)
        except Exception:
            continue

        try:
            text = raw.decode("utf-8")
            if ";" in text and "," in text:
                return text
        except Exception:
            pass

        for wbits in (15, -15, 47):
            try:
                decoded = zlib.decompress(raw, wbits=wbits)
                text = decoded.decode("utf-8", errors="ignore")
                if ";" in text and "," in text:
                    return text
            except Exception:
                continue

    # XOR fallback keys
    for key in (11, 13, 17, 0x6C, 0xFF):
        try:
            txt = _xor_decode(level_string, key)
        except Exception:
            continue
        if ";" in txt and "," in txt:
            return txt

    # repeating XOR key
    try:
        txt = _xor_decode_repeating(level_string, "26364")
        if ";" in txt and "," in txt:
            return txt
    except Exception:
        pass

    return None


def _extract_level_string(row: Dict) -> str:
    for key in ("level_string", "level_string_base64", "level_string_encoded", "level_data", "level"):
        value = row.get(key)
        if isinstance(value, bytes):
            try:
                value = value.decode("utf-8", errors="ignore")
            except Exception:
                value = ""
        if isinstance(value, str) and value:
            return value
    return ""


def decode_level_string_to_objects(
    level_string: str,
    world_height: float = 12.0,
    unit_scale: float = GD_UNIT_SCALE,
    treat_unknown_as_block: bool = False,
    allow_out_of_bounds: bool = False,
    auto_scale: bool = False,
) -> Tuple[List[Tuple], float]:
    decoded = _decode_level_string(level_string)
    if not decoded:
        return [], 0.0

    raw_items: List[Tuple[int, float, float, float, Dict[str, str]]] = []
    max_x_raw = None
    min_y_raw = None
    max_y_raw = None

    def _add_raw(obj_id, x_raw, y_raw, scale, kv):
        nonlocal max_x_raw, min_y_raw, max_y_raw
        raw_items.append((obj_id, x_raw, y_raw, scale, kv))
        if max_x_raw is None or x_raw > max_x_raw:
            max_x_raw = x_raw
        if min_y_raw is None or y_raw < min_y_raw:
            min_y_raw = y_raw
        if max_y_raw is None or y_raw > max_y_raw:
            max_y_raw = y_raw

    if "|" in decoded and "_" in decoded:
        for obj_str in decoded.split("|"):
            if not obj_str:
                continue
            if obj_str.startswith("kS"):
                p = obj_str.find("1_")
                if p == -1:
                    continue
                obj_str = obj_str[p:]

            parts = obj_str.split("_")
            if len(parts) < 6:
                continue

            kv: Dict[str, str] = {}
            for i in range(0, len(parts) - 1, 2):
                kv[parts[i]] = parts[i + 1]

            obj_id = _safe_int(kv.get("1", None), default=-1)
            if obj_id < 0:
                continue

            x_raw = _safe_float(kv.get("2", None), default=None)
            y_raw = _safe_float(kv.get("3", None), default=None)
            if x_raw is None or y_raw is None:
                continue
            scale = max(_safe_float(kv.get("32", None), default=1.0), 0.1)
            _add_raw(obj_id, x_raw, y_raw, scale, kv)
    else:
        for obj_str in decoded.split(";"):
            if not obj_str:
                continue
            parts = obj_str.split(",")
            if len(parts) < 3:
                continue
            obj_id = _safe_int(parts[0], default=-1)
            if obj_id < 0:
                continue
            x_raw = _safe_float(parts[1], default=None)
            y_raw = _safe_float(parts[2], default=None)
            if x_raw is None or y_raw is None:
                continue
            _add_raw(obj_id, x_raw, y_raw, 1.0, {})

    if not raw_items or max_x_raw is None:
        return [], 0.0

    # optional auto scale
    if auto_scale and min_y_raw is not None and max_y_raw is not None:
        span_y = max_y_raw - min_y_raw
        if span_y > 0:
            target = world_height * unit_scale * 0.8
            s = max(0.2, min(2.0, target / span_y))
        else:
            s = 1.0
    else:
        s = 1.0

    objs: List[Tuple] = []
    for obj_id, x_raw, y_raw, scale, kv in raw_items:
        x = x_raw * s / unit_scale
        y = y_raw * s / unit_scale

        if obj_id in GD_BLOCK_IDS:
            objs.append((OBJ_BLOCK, x, y, scale))
        elif obj_id in GD_SPIKE_IDS:
            objs.append((OBJ_SPIKE, x, y, scale))
        else:
            if treat_unknown_as_block:
                objs.append((OBJ_BLOCK, x, y, scale))

    length = float(max_x_raw * s / unit_scale)
    if not allow_out_of_bounds:
        objs = [(t, x, min(max(y, 0.0), world_height), p) for (t, x, y, p) in objs]

    return objs, length


class GDHFEnv:
    def __init__(
        self,
        split: str,
        train_ds,
        val_ds,
        train_idx_by_diff: Dict[str, List[int]],
        val_idx_by_diff: Dict[str, List[int]],
        bucket: str = "hard",
        seed: int = 42,
        use_hf_geometry: bool = True,
        lookahead_mult: float = 10.0,
        train_sampler: Any = None,
        val_sampler: Any = None,
    ):
        assert split in ("train", "val")
        self.split = split
        self.train_ds = train_ds
        self.val_ds = val_ds
        self.train_idx_by_diff = train_idx_by_diff or {}
        self.val_idx_by_diff = val_idx_by_diff or {}
        self.bucket = bucket

        # streaming samplers (preferred)
        self.train_sampler = train_sampler
        self.val_sampler = val_sampler

        self.initial_seed = seed if seed is not None else 42
        self.rng = np.random.RandomState(self.initial_seed)
        self.vis_dropout = 0.0  # default off

        self.difficulty = bucket
        self.forced_mode = None

        self.engine = PhysicsEngine()
        self.generator = LevelGenerator()

        self.max_steps = 10000

        self.use_hf_geometry = use_hf_geometry
        self.obs_lookahead_mult = lookahead_mult
        self.decode_failures = 0
        self.current_hf_level_meta = None
        self._forced_row_idx = None  # type: Optional[int]


        # Interaction tracking
        self.pending_interaction_active = False
        self.pending_interaction_reward = 0.0
        self.pending_interaction_penalty = 0.0
        self.pending_interaction_expires = 0
        self.last_interaction_time = -1
        self.last_interaction_type = -1

        self.reset()

    def _sample_row(self) -> Dict:
        # NEW: forced row index overrides everything (one-shot)
        if self._forced_row_idx is not None:
            ds = self.train_ds if self.split == "train" else self.val_ds
            if ds is None:
                raise ValueError("Forced row_idx requested but dataset is None.")
            row_idx = int(self._forced_row_idx)
            self._forced_row_idx = None
            return ds[row_idx]

        # Preferred: streaming sampler (bounded RAM)
        if self.split == "train" and self.train_sampler is not None:
            return self.train_sampler.sample(self.bucket)
        if self.split == "val" and self.val_sampler is not None:
            return self.val_sampler.sample(self.bucket)

        # Fallback: indexed dataset sampling
        ds = self.train_ds if self.split == "train" else self.val_ds
        idx_by_diff = self.train_idx_by_diff if self.split == "train" else self.val_idx_by_diff
        idx_list = idx_by_diff.get(self.bucket, [])

        if not idx_list:
            for candidate in idx_by_diff.values():
                if candidate:
                    idx_list = candidate
                    break

        if not idx_list:
            raise ValueError("No HF indices available for the requested bucket (and no sampler).")

        row_idx = idx_list[int(self.rng.randint(0, len(idx_list)))]
        return ds[row_idx]

    def force_next_row_idx(self, row_idx: int):
        """Force the next reset() to use a specific HF dataset row index once."""
        self._forced_row_idx = int(row_idx)


    def reset(self):
        row = self._sample_row()
        self.current_hf_level_meta = row

        self.engine.reset()

        if self.use_hf_geometry:
            level_string = _extract_level_string(row)
            objs, length = decode_level_string_to_objects(
                level_string=level_string,
                world_height=self.engine.world_height,
                auto_scale=True,
            )

            if not objs:
                objs, length = decode_level_string_to_objects(
                    level_string=level_string,
                    world_height=self.engine.world_height,
                    treat_unknown_as_block=True,
                    allow_out_of_bounds=False,
                    auto_scale=True,
                )

            if not objs:
                self.decode_failures += 1
                objs, length = self.generator.generate(self.rng, self.difficulty, MODES, self.forced_mode)
        else:
            objs, length = self.generator.generate(self.rng, self.difficulty, MODES, self.forced_mode)

        self.engine.load_level(objs, length)
        if self.forced_mode:
            self.engine.current_mode = self.forced_mode

        return self._get_obs()

    def _get_obs(self):
        # keep your original obs logic if you already have one
        try:
            mode_idx = MODES.index(self.engine.current_mode)
        except ValueError:
            mode_idx = 0

        speed_mult = SPEED_MAP[self.engine.current_speed_idx]

        base_info = [
            self.engine.y / self.engine.world_height,
            self.engine.vy / 25.0,
            float(self.engine.gravity_sign),
            mode_idx / 6.0,
            speed_mult / 1.6,
            self.engine.is_mirrored,
            self.engine.is_mini,
        ]

        current_speed = BASE_SPEED * speed_mult
        search_range = self.obs_lookahead_mult * current_speed

        found = []
        for obj in self.engine.objects:
            ox = obj[1]
            forward = self.engine.scroll_dir * (ox - self.engine.x)
            if -1.0 < forward < search_range:
                found.append((forward, obj))
        found.sort(key=lambda t: t[0])

        # Blend near objects with some far lookahead (same as env_random)
        if len(found) > 10:
            near_count = 5
            near = found[:near_count]
            remainder = found[near_count:]
            far_needed = 10 - len(near)
            if remainder:
                if len(remainder) <= far_needed:
                    far = remainder
                else:
                    idxs = np.linspace(0, len(remainder) - 1, far_needed, dtype=int)
                    far = [remainder[i] for i in idxs]
                found = near + far
            else:
                found = near
        else:
            found = found[:10]


        obs_obstacles = []
        for i in range(10):
            if i < len(found):
                forward, obj = found[i]
                dist = forward / 20.0
                y_pos = obj[2] / self.engine.world_height

                raw_type = norm_obj_type(int(obj[0]))
                param = encode_obj_param(obj, self.engine)

                # optional: visual dropout for robustness
                if hasattr(self, "vis_dropout") and self.vis_dropout > 0:
                    otype = int(obj[0])
                    if otype in (
                        OBJ_ORB, OBJ_PAD,
                        OBJ_PORTAL_MODE, OBJ_PORTAL_SPEED, OBJ_PORTAL_GRAVITY,
                        OBJ_PORTAL_MIRROR, OBJ_PORTAL_SIZE, OBJ_PORTAL_TELEPORT
                    ):
                        if self.rng.rand() < float(self.vis_dropout):
                            # drop semantics (simulate missed visual recognition)
                            param = 0.0
                            raw_type = 0.0

                obs_obstacles.extend([dist, y_pos, param, raw_type])
            else:
                obs_obstacles.extend([1.0, 0.0, 0.0, -1.0])


        return np.array(base_info + obs_obstacles, dtype=np.float32)

    def step(self, action: int):
        # Snapshot before step for reward shaping
        prev_mode = self.engine.current_mode
        prev_speed = self.engine.current_speed_idx
        prev_grav = self.engine.gravity_sign
        prev_size = self.engine.is_mini
        prev_vy = self.engine.vy
        prev_x = self.engine.x
        was_dashing = self.engine.is_dashing

        # Physics step
        status, _ = self.engine.step(action)

        # Progress reward
        forward_dx = self.engine.scroll_dir * (self.engine.x - prev_x)
        progress_reward = max(forward_dx, 0.0) * 1.0

        # Interaction bonuses
        interaction_bonus = 0.0
        if self.engine.current_mode != prev_mode:
            interaction_bonus += 0.05
        if self.engine.current_speed_idx != prev_speed:
            interaction_bonus += 0.05
        if self.engine.gravity_sign != prev_grav:
            interaction_bonus += 0.05
        if self.engine.is_mini != prev_size:
            interaction_bonus += 0.02

        # Orb/Pad: detect via vertical acceleration spike
        accel = (self.engine.vy - prev_vy) / self.engine.dt
        triggered = False
        if abs(accel) > 80.0:
            interaction_bonus += 0.02
            triggered = True

        # Dash bonuses
        dash_bonus = 0.0
        if self.engine.is_dashing and not was_dashing:
            dash_bonus += 0.3
            triggered = True
        if self.engine.is_dashing:
            dash_bonus += 0.01

        # Portal reward: robust band trigger
        portal_bonus = 0.0
        portal_half_width = 0.6  # half-width of trigger band around portal center
        x_prev, x_curr = prev_x, self.engine.x
        for obj in self.engine.objects:
            if obj[0] not in (
                OBJ_PORTAL_MODE,
                OBJ_PORTAL_SPEED,
                OBJ_PORTAL_GRAVITY,
                OBJ_PORTAL_MIRROR,
                OBJ_PORTAL_SIZE,
                OBJ_PORTAL_TELEPORT,
            ):
                continue
            ox, oy = obj[1], obj[2]
            left, right = ox - portal_half_width, ox + portal_half_width
            prev_inside = left <= x_prev <= right
            segment_hits = (min(x_prev, x_curr) <= right) and (max(x_prev, x_curr) >= left)
            entered_band = segment_hits and (not prev_inside)

            if entered_band:
                # Teleport portal requires y overlap (engine also checks)
                if obj[0] == OBJ_PORTAL_TELEPORT and abs(self.engine.y - oy) > 0.8:
                    continue
                portal_bonus += 0.1
                triggered = True

        # Time and action costs to discourage spamming
        time_penalty = -0.002
        action_penalty = -0.003 if action == 1 else 0.0

        # Delayed bonus/penalty: must survive for a short window after interaction
        delayed_bonus = 0.0
        if triggered:
            self.pending_interaction_active = True
            self.pending_interaction_reward = 0.2
            self.pending_interaction_penalty = -0.4
            self.pending_interaction_expires = self.engine.step_count + 20  # about 1/3 second
        if self.pending_interaction_active:
            if self.engine.step_count >= self.pending_interaction_expires and status != "dead":
                delayed_bonus += self.pending_interaction_reward
                self.pending_interaction_active = False
            elif status == "dead":
                delayed_bonus += self.pending_interaction_penalty
                self.pending_interaction_active = False

        reward = (
            progress_reward
            + interaction_bonus
            + dash_bonus
            + portal_bonus
            + delayed_bonus
            + time_penalty
            + action_penalty
        )
        done = False
        info = {"is_success": False}

        # Terminal handling
        if status == "dead":
            reward = -20.0
            done = True
        elif (self.engine.scroll_dir > 0 and self.engine.x >= self.engine.level_length) or (
            self.engine.scroll_dir < 0 and self.engine.x <= 0.0
        ):
            reward += 200.0
            done = True
            info["is_success"] = True

        if self.engine.step_count >= self.max_steps:
            done = True

        self.last_action = action
        return self._get_obs(), reward, done, info
    
    