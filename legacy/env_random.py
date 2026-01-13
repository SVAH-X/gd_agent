import numpy as np
from legacy.gd_constants import *
from legacy.gd_engine import PhysicsEngine
from legacy.gd_level_gen import LevelGenerator


class GDRandomEnv:
    def __init__(self, difficulty: str = "", seed=None, lookahead_mult: float = 10.0):
        self.initial_seed = seed if seed is not None else 42
        self.rng = np.random.RandomState(self.initial_seed)
        self.vis_dropout = 0.0  # default off

        self.current_seed_offset = 0
        self.difficulty = difficulty
        self.forced_mode = None
        self.obs_lookahead_mult = lookahead_mult

        # Delayed interaction rewards to encourage survival
        self.pending_interaction_active = False
        self.pending_interaction_reward = 0.0
        self.pending_interaction_penalty = 0.0
        self.pending_interaction_expires = 0

        self.engine = PhysicsEngine()
        self.generator = LevelGenerator()

        self.max_steps = 10000
        self.reset()

        # Record last interaction state (reserved for debugging/analysis)
        self.last_interaction_time = -1
        self.last_interaction_type = -1

    def set_difficulty(self, difficulty: str):
        self.difficulty = difficulty
        print(f">>> Difficulty: {difficulty.upper()}")

    def next_level(self):
        self.current_seed_offset += 1
        return self.reset()

    def set_mode_override(self, mode):
        self.forced_mode = mode
        mode_str = mode.upper() if mode else "MIXED"
        print(f">>> TRAINING FOCUS: {mode_str} <<<")

    def reset(self):
        current_seed = self.initial_seed + self.current_seed_offset
        self.rng = np.random.RandomState(current_seed + 99991)
        self.engine.reset(seed=current_seed)
        self.pending_interaction_active = False
        self.pending_interaction_reward = 0.0
        self.pending_interaction_penalty = 0.0
        self.pending_interaction_expires = 0

        rng = np.random.RandomState(current_seed)
        objs, length = self.generator.generate(rng, self.difficulty, MODES, self.forced_mode)

        self.engine.load_level(objs, length)

        if self.forced_mode:
            self.engine.current_mode = self.forced_mode

        return self._get_obs()

    def _get_obs(self):
        # Obs dim = 47: base(7) + 10 obstacles * 4 params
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

        # Lookahead: take up to 10 objects ahead within a farther range
        current_speed = BASE_SPEED * speed_mult
        search_range = self.obs_lookahead_mult * current_speed

        found = []
        for obj in self.engine.objects:
            ox = obj[1]
            forward = self.engine.scroll_dir * (ox - self.engine.x)
            if -1.0 < forward < search_range:
                found.append((forward, obj))
        found.sort(key=lambda t: t[0])

        # Blend near objects with some far lookahead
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

        # Portal reward: expand trigger band so edge contacts count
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
