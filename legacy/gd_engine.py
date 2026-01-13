import numpy as np
from legacy.gd_constants import *


class PhysicsEngine:
    def __init__(self):
        self.reset()

    def reset(self, seed=None):
        self.x = 0.0
        self.y = 0.0
        self.prev_x = 0.0
        self.prev_y = 0.0
        self.vy = 0.0
        self.gravity_sign = 1.0
        self.current_mode = "cube"
        self.current_speed_idx = 1
        self.on_ground = True
        self.last_action = 0
        self.jump_timer = 0.0
        self.step_count = 0
        self.scroll_dir = 1.0
        self.is_mirrored = 0.0
        self.is_mini = 0.0
        self.is_dashing = False
        self.dash_target_y = 0.0
        self.objects = []
        self.level_length = 1000.0
        self.world_height = 12.0
        self.dt = 1.0 / 60.0
        rng = np.random.RandomState(seed)
        self.gravity_mag = rng.uniform(49.0, 51.0)

    def load_level(self, objects, length):
        self.objects = objects
        self.level_length = length

    def step(self, action):
        self.step_count += 1
        just_pressed = action == 1 and self.last_action == 0
        is_holding = action == 1
        self.prev_x = self.x
        self.prev_y = self.y
        prev_grav = self.gravity_sign

        self._check_interactive_objects(just_pressed, is_holding)
        self._apply_mode_physics(just_pressed, is_holding)

        speed_mult = SPEED_MAP[self.current_speed_idx]
        self.x += self.scroll_dir * BASE_SPEED * speed_mult * self.dt
        self.y += self.vy * self.dt

        self._check_portals()
        status, ground_y = self._check_collision()
        if status == "landed":
            self.y = ground_y
            self.vy = 0.0
            self.on_ground = True
            self.is_dashing = False

        self.last_action = action
        return status, prev_grav

    def _apply_mode_physics(self, just_pressed, is_holding):
        if self.is_dashing:
            if not is_holding:
                self.is_dashing = False
            else:
                self.vy = (self.dash_target_y - self.y) * 10.0
            return

        if self.current_mode != "wave":
            grav_mult = 1.2 if self.is_mini > 0.5 else 1.0
            self.vy -= self.gravity_sign * (self.gravity_mag * grav_mult) * self.dt

        mini_idx = 1 if self.is_mini > 0.5 else 0

        if self.current_mode == "cube":
            if is_holding and self.on_ground:
                self.vy = JUMP_VEL_CUBE[mini_idx] * self.gravity_sign
                self.on_ground = False
        elif self.current_mode == "ship":
            if is_holding:
                tm = 1.2 if mini_idx == 1 else 1.0
                self.vy += self.gravity_sign * (self.gravity_mag * 2.4 * tm) * self.dt
            self.vy = np.clip(self.vy, -20.0, 20.0)
        elif self.current_mode == "ball":
            if just_pressed and self.on_ground:
                self.gravity_sign *= -1.0
                self.on_ground = False
                self.vy = -5.0 * self.gravity_sign
        elif self.current_mode == "ufo":
            if just_pressed:
                if abs(self.vy) < 15.0:
                    jp = 10.0 if mini_idx == 1 else 12.0
                    self.vy = jp * self.gravity_sign
                self.on_ground = False
        elif self.current_mode == "wave":
            sm = SPEED_MAP[self.current_speed_idx]
            ms = 1.5 if mini_idx == 1 else 1.0
            slope = 20.0 * sm * ms
            if self.gravity_sign > 0:
                self.vy = slope if is_holding else -slope
            else:
                self.vy = -slope if is_holding else slope
        elif self.current_mode == "robot":
            if just_pressed and self.on_ground:
                jv = JUMP_VEL_ROBOT[mini_idx]
                self.vy = (jv * 0.5) * self.gravity_sign
                self.on_ground = False
                self.jump_timer = 0.0
            elif is_holding and not self.on_ground and self.jump_timer < 0.25:
                self.jump_timer += self.dt
                self.vy += self.gravity_sign * self.gravity_mag * 0.5 * self.dt
        elif self.current_mode == "spider":
            if just_pressed and self.on_ground:
                self.gravity_sign *= -1.0
                self.vy = 0.0
                self.y = self._find_spider_surface(self.gravity_sign)
                self.on_ground = True

    def _find_spider_surface(self, new_gravity):
        # Find the nearest surface above/below for spider flip
        min_dist = 999.0
        p_l, p_r = self.x - 0.25, self.x + 0.25

        if new_gravity > 0:  # Gravity Down: search below
            best_y = 0.0
            for obj in self.objects:
                if obj[0] != OBJ_BLOCK:
                    continue
                s_l, s_r, s_t = obj[1] - 0.5, obj[1] + 0.5, obj[2] + obj[3]
                if s_t <= self.y and (self.y - s_t) < min_dist:
                    if not (p_r < s_l or p_l > s_r):
                        min_dist = self.y - s_t
                        best_y = s_t
            return best_y
        else:  # Gravity Up: search above
            best_y = self.world_height
            for obj in self.objects:
                if obj[0] != OBJ_BLOCK:
                    continue
                s_l, s_r = obj[1] - 0.5, obj[1] + 0.5
                s_b = obj[2]  # block bottom
                if s_b >= self.y and (s_b - self.y) < min_dist:
                    if not (p_r < s_l or p_l > s_r):
                        min_dist = s_b - self.y
                        best_y = s_b - 0.8  # snap with headroom
            return best_y

    def _check_collision(self):
        if self.y < -1.0 or self.y > self.world_height + 1:
            return "dead", 0.0
        cand_y = -999.0 if self.gravity_sign > 0 else 999.0
        has_landed = False
        player_size = 0.4 if self.is_mini > 0.5 else 0.8
        p_h = player_size / 2.0
        corner_tolerance = 0.4

        for obj in self.objects:
            if obj[0] not in (OBJ_SPIKE, OBJ_BLOCK):
                continue
            is_solid = obj[0] == OBJ_BLOCK
            h = obj[3] if len(obj) > 3 else 1.0
            s_w = 0.9 if is_solid else 0.3
            if (
                self.x + p_h > obj[1] - s_w / 2
                and self.x - p_h < obj[1] + s_w / 2
                and self.y + player_size > obj[2]
                and self.y < obj[2] + h
            ):
                if not is_solid:
                    return "dead", 0.0

                valid = False
                snap = 0.0
                if self.gravity_sign > 0:
                    if self.prev_y >= obj[2] + h - 0.15 and self.vy <= 0.1:
                        valid = True
                        snap = obj[2] + h
                    elif (obj[2] + h - self.prev_y) < corner_tolerance and self.vy <= 0.1:
                        valid = True
                        snap = obj[2] + h
                else:
                    if self.prev_y + player_size <= obj[2] + 0.15 and self.vy >= -0.1:
                        valid = True
                        snap = obj[2] - player_size
                    elif (self.prev_y + player_size - obj[2]) < corner_tolerance and self.vy >= -0.1:
                        valid = True
                        snap = obj[2] - player_size

                if valid:
                    has_landed = True
                    cand_y = max(cand_y, snap) if self.gravity_sign > 0 else min(cand_y, snap)
                else:
                    return "dead", 0.0

        if has_landed:
            return "landed", cand_y
        if self.y <= 0:
            return ("landed", 0.0) if self.gravity_sign > 0 else ("dead", 0.0)
        if self.y >= self.world_height:
            return ("landed", self.world_height) if self.gravity_sign < 0 else ("dead", 0.0)
        return "alive", 0.0

    def _check_interactive_objects(self, just_pressed, is_holding):
        # Handles pads and orbs interactions
        for obj in self.objects:
            otype, ox, oy = obj[0], obj[1], obj[2]
            param = obj[3] if len(obj) > 3 else 0.0
            if otype == OBJ_PAD:
                if abs(self.x - ox) < 0.8 and abs(self.y - oy) < 0.8:
                    force = 18.0
                    if param == 0:
                        force = 22.0
                    elif param == 1:
                        force = 15.0
                    elif param == 2:
                        force = 28.0
                    elif param == 3:
                        self.gravity_sign *= -1.0
                        force = 0.0
                        self.vy = 5.0 * self.gravity_sign
                    if param != 3:
                        self.vy = force * self.gravity_sign
                    self.on_ground = False
            elif otype == OBJ_ORB:
                if is_holding:
                    if abs(self.x - ox) < 1.2 and abs(self.y - oy) < 1.2:
                        if param == 6:
                            self.is_dashing = True
                            self.dash_target_y = oy
                            self.vy = 0.0
                        elif param == 7:
                            if not self.is_dashing:
                                self.gravity_sign *= -1.0
                            self.is_dashing = True
                            self.dash_target_y = oy
                            self.vy = 0.0
                        elif just_pressed:
                            self.is_dashing = False
                            if param == 0:
                                self.vy = 19.5 * self.gravity_sign
                                self.on_ground = False
                            elif param == 1:
                                self.vy = 12.0 * self.gravity_sign
                                self.on_ground = False
                            elif param == 2:
                                self.vy = 25.0 * self.gravity_sign
                                self.on_ground = False
                            elif param == 3:
                                self.gravity_sign *= -1.0
                                self.vy = 5.0 * self.gravity_sign
                                self.on_ground = False
                            elif param == 4:
                                self.gravity_sign *= -1.0
                                self.vy = 19.5 * self.gravity_sign
                                self.on_ground = False
                            elif param == 5:
                                self.vy = -40.0 * self.gravity_sign
                                self.on_ground = False

    def _check_portals(self):
        portal_half_width = 0.6  # half-width of trigger band around portal center
        x_prev, x_curr = self.prev_x, self.x
        for obj in self.objects:
            otype, ox, oy = obj[0], obj[1], obj[2]
            if otype not in (
                OBJ_PORTAL_MODE,
                OBJ_PORTAL_SPEED,
                OBJ_PORTAL_GRAVITY,
                OBJ_PORTAL_MIRROR,
                OBJ_PORTAL_SIZE,
                OBJ_PORTAL_TELEPORT,
            ):
                continue
            left, right = ox - portal_half_width, ox + portal_half_width
            if self.scroll_dir > 0:
                entered_band = x_prev < left <= x_curr
            elif self.scroll_dir < 0:
                entered_band = x_prev > right >= x_curr
            else:
                entered_band = min(x_prev, x_curr) <= right and max(x_prev, x_curr) >= left
            if not entered_band:
                continue

            param = obj[3] if len(obj) > 3 else 0.0
            extra = obj[4] if len(obj) > 4 else 0

            if otype == OBJ_PORTAL_MODE:
                if self.current_mode != extra:
                    self.current_mode = extra
                    self.vy = 0.0
                    self.on_ground = False
                    self.is_dashing = False
                    self.y = float(np.clip(self.y, 0.1, self.world_height - 0.1))
            elif otype == OBJ_PORTAL_SPEED:
                self.current_speed_idx = int(param)
            elif otype == OBJ_PORTAL_GRAVITY:
                new_sign = float(param)
                if new_sign == self.gravity_sign:
                    new_sign = -self.gravity_sign  # fallback: ensure gravity flips if portal matches current sign
                if self.gravity_sign != new_sign:
                    self.gravity_sign = new_sign
                    self.vy *= 0.5
                    self.on_ground = False
            elif otype == OBJ_PORTAL_MIRROR:
                self.scroll_dir *= -1.0
                self.is_mirrored = 1.0 if self.scroll_dir < 0 else 0.0
            elif otype == OBJ_PORTAL_SIZE:
                self.is_mini = float(param)
            elif otype == OBJ_PORTAL_TELEPORT:
                # Teleport requires actual overlap in both x and y, not just band entry.
                tele_half_height = 0.8  # small vertical tolerance around portal center
                y_overlap = abs(self.y - oy) <= tele_half_height
                if not y_overlap:
                    continue
                color = int(param)
                target = self._find_teleport_target(color, ox)
                if target is not None:
                    tx, ty = target
                    self.x = tx + 0.1 * self.scroll_dir  # small offset to avoid retrigger
                    self.prev_x = self.x
                    self.y = np.clip(ty, 0.1, self.world_height - 0.1)
                    self.prev_y = self.y
                    self.vy = 0.0

    def _find_teleport_target(self, color, from_x):
        # Find paired teleport of same color; prefer ahead, otherwise nearest
        same_color = [obj for obj in self.objects if obj[0] == OBJ_PORTAL_TELEPORT and int(obj[3]) == color]
        if len(same_color) < 2:
            return None
        ahead = [obj for obj in same_color if obj[1] * self.scroll_dir > from_x * self.scroll_dir + 0.01]
        if ahead:
            target = min(ahead, key=lambda o: self.scroll_dir * o[1])
        else:
            target = min(same_color, key=lambda o: abs(o[1] - from_x))
        return target[1], target[2] + 1.0
