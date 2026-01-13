# ===============================
# gd_level_gen.py — FINAL VERSION (fixed SPEED_MAP usage)
# ===============================

import numpy as np
from legacy.gd_constants import *

class LevelGenerator:

    def generate(self, rng, difficulty, modes_list, forced_mode=None):
        """
        Generate a Geometry Dash–style mixed-level that ALWAYS includes:
        - Every mode at least once (if forced_mode=None)
        - At least one of each portal type:
            speed, gravity, size(mini), mirror, teleport
        - At least one pad
        - At least one orb (jump/gravity/black etc.)
        - At least one dash orb (6,7)
        
        Also generates normal segments based on difficulty density.
        """

        objs = []
        cx = 30.0
        floor_y = 0.0
        world_height = 12.0
        base_y = floor_y + 1.5
        last_obs_x = -1e9
        last_gap_center = None

        # Track what elements appear during natural generation
        used_speed = used_grav = used_size = False
        used_dash = used_orb = used_pad = used_tele = False
        used_mirror = False
        used_modes = set()

        # Starting mode
        current_grav = 1.0
        if forced_mode is None:
            start_mode = rng.choice(modes_list)
            start_portal_x = 2.0
            objs.append((OBJ_PORTAL_MODE, start_portal_x, base_y, 0.0, start_mode))
            current_gen_mode = start_mode
            used_modes.add(start_mode)
            cx = max(cx, start_portal_x + 10.0)
        else:
            current_gen_mode = forced_mode
            used_modes.add(current_gen_mode)

        # Difficulty → segment density
        if difficulty == "easy":
            density = 0.30
        elif difficulty == "medium":
            density = 0.50
        elif difficulty == "hard":
            density = 0.70
        else:
            density = 0.85

        # Number of segments
        num_segments = {
            "easy": 4,
            "medium": 6,
            "hard": 8,
            "extreme": 10
        }.get(difficulty, 6)

        # ===========================
        # Generation Loop
        # ===========================
        for seg in range(num_segments):

            # If forced mode training, do not insert random mode portals
            event_types = ["mode", "speed", "grav", "size", "teleport", "mirror", "none"]
            if forced_mode is not None:
                event = "none"
            else:
                event = rng.choice(
                    event_types,
                    p=[0.25, 0.15, 0.15, 0.10, 0.10, 0.05, 0.20]
                )

            # ==================
            # Mode portal
            # ==================
            if event == "mode" and forced_mode is None:
                new_mode = rng.choice(modes_list)
                objs.append((OBJ_PORTAL_MODE, cx, base_y, 0.0, new_mode))
                current_gen_mode = new_mode
                used_modes.add(new_mode)
                cx += 10.0

            # ==================
            # Speed portal
            # ==================
            elif event == "speed":
                # FIX: use SPEED_MAP length instead of undefined SPEEDS
                sp_idx = int(rng.randint(0, len(SPEED_MAP)))
                objs.append((OBJ_PORTAL_SPEED, cx, base_y, float(sp_idx), 0))
                used_speed = True
                cx += 6.0

            # ==================
            # Gravity portal
            # ==================
            elif event == "grav":
                g = float(rng.choice([1.0, -1.0]))
                if g == current_grav:
                    g = -current_grav  # force an actual flip
                objs.append((OBJ_PORTAL_GRAVITY, cx, base_y, g, 0))
                used_grav = True
                current_grav = g
                cx += 6.0

            # ==================
            # Size portal
            # ==================
            elif event == "size":
                size_flag = float(rng.choice([0.0, 1.0]))  # 1.0 = mini
                objs.append((OBJ_PORTAL_SIZE, cx, base_y, size_flag, 0))
                used_size = True
                cx += 6.0

            # ==================
            # Mirror portal
            # ==================
            elif event == "mirror":
                objs.append((OBJ_PORTAL_MIRROR, cx, base_y, 0.0, 0))
                used_mirror = True
                cx += 6.0

            # ==================
            # Teleport portal pair
            # ==================
            elif event == "teleport":
                color = int(rng.randint(0, 4))
                entry_x = cx
                exit_x = cx + 25.0
                objs.append((OBJ_PORTAL_TELEPORT, entry_x, base_y, float(color), 0))
                objs.append((OBJ_PORTAL_TELEPORT, exit_x, base_y, float(color), 0))

                used_tele = True
                cx = exit_x + 6.0

            # ===========================
            # Generate segment terrain
            # ===========================
            segment_start_x = cx
            seg_len = int(rng.randint(60, 110))
            end_x = cx + seg_len

            # Terrain rules per mode
            if current_gen_mode == "spider":
                place_on_ceiling = current_grav < 0
                while cx < end_x:
                    spike_y = (world_height - 1.0) if place_on_ceiling else floor_y
                    objs.append((OBJ_SPIKE, cx, spike_y, 1.0, 0))
                    if rng.rand() < 0.2:
                        block_h = rng.uniform(1.0, 3.0)
                        block_y = (world_height - block_h) if place_on_ceiling else floor_y
                        objs.append((OBJ_BLOCK, cx, block_y, block_h, 0))
                    place_on_ceiling = not place_on_ceiling
                    cx += rng.uniform(3.5, 6.5)

            elif current_gen_mode in ["cube", "robot", "ball"]:
                current_height = 0.0
                while cx < end_x:
                    if rng.rand() < density:
                        kind = rng.choice(["spike", "block_up", "block_down"])
                        if kind == "spike":
                            spike_y = current_height if current_grav > 0 else (12.0 - 1.0)
                            objs.append((OBJ_SPIKE, cx, spike_y, 1.0, 0))
                        elif kind == "block_up":
                            current_height = min(current_height + 1.0, 7.0)
                            objs.append((OBJ_BLOCK, cx, floor_y, current_height, 0))
                        else:
                            current_height = max(current_height - 1.0, 0.0)
                            objs.append((OBJ_BLOCK, cx, floor_y, current_height, 0))
                    cx += rng.uniform(3.5, 7.0)

            elif current_gen_mode == "wave":
                curr_y = 6.0
                gap = 3.2
                wx = cx
                while wx < end_x:
                    curr_y += rng.uniform(-1.4, 1.4)
                    curr_y = np.clip(curr_y, 2.0 + gap, 12.0 - 2.0 - gap)
                    # bottom wall
                    h1 = curr_y - gap
                    if h1 > 0.3:
                        objs.append((OBJ_SPIKE, wx, 0.0, h1, 0))
                    # top wall
                    h2y = curr_y + gap
                    if h2y < 10.5:
                        objs.append((OBJ_SPIKE, wx, h2y, 10.5 - h2y, 0))
                    wx += 3.5
                cx = end_x

            else:  # ship, ufo
                while cx < end_x:
                    if rng.rand() < density:
                        h_ground = rng.uniform(1.0, 5.0)
                        objs.append((OBJ_SPIKE, cx, 0.0, h_ground, 0))
                        upper_y = rng.uniform(7.0, 11.0)
                        objs.append((OBJ_SPIKE, cx, upper_y, 12.0 - upper_y, 0))
                    cx += 7.0

            # Per-segment orb/pad spawns so interactions appear early
            ceiling_path_y = world_height - 1.5
            if rng.rand() < 0.25:
                orb_type = int(rng.choice([0, 1, 2, 3, 4, 5]))
                orb_x = float(rng.uniform(segment_start_x + 4.0, end_x - 4.0))
                orb_y = base_y if current_grav > 0 else ceiling_path_y
                objs.append((OBJ_ORB, orb_x, orb_y, float(orb_type), 0))
                used_orb = True

            if rng.rand() < 0.15:
                pad_type = int(rng.choice([0, 1, 2, 3]))
                pad_x = float(rng.uniform(segment_start_x + 4.0, end_x - 4.0))
                pad_y = floor_y if current_grav > 0 else ceiling_path_y
                objs.append((OBJ_PAD, pad_x, pad_y, float(pad_type), 0))
                used_pad = True

            cx += 8.0  # spacing before next segment

        # =====================================
        # Final stage: FORCE ADD missing items
        # =====================================

        inject_x = cx + 15.0
        base_y = floor_y + 1.5

        # 1. Ensure ALL modes appear
        if forced_mode is None:
            for m in modes_list:
                if m not in used_modes:
                    objs.append((OBJ_PORTAL_MODE, inject_x, base_y, 0.0, m))
                    inject_x += 10.0

        # 2. Speed portal
        if not used_speed:
            # FIX: use SPEED_MAP length instead of undefined SPEEDS
            sp_idx = int(rng.randint(0, len(SPEED_MAP)))
            objs.append((OBJ_PORTAL_SPEED, inject_x, base_y, float(sp_idx), 0))
            inject_x += 6.0

        # 3. Gravity portal
        if not used_grav or current_grav != 1.0:
            if current_grav != 1.0:
                g = 1.0  # force return to default gravity
            else:
                g = float(rng.choice([1.0, -1.0]))
                if g == current_grav:
                    g = -current_grav  # ensure an actual flip is possible
            objs.append((OBJ_PORTAL_GRAVITY, inject_x, base_y, g, 0))
            current_grav = g
            inject_x += 6.0

        # 4. Size portal
        if not used_size:
            objs.append((OBJ_PORTAL_SIZE, inject_x, base_y, 1.0, 0))
            inject_x += 6.0

        # 5. Mirror portal
        if not used_mirror:
            objs.append((OBJ_PORTAL_MIRROR, inject_x, base_y, 0.0, 0))
            inject_x += 6.0

        # 6. Pad
        if not used_pad:
            pad_type = int(rng.choice([0, 1, 2, 3]))
            objs.append((OBJ_PAD, inject_x, floor_y, float(pad_type), 0))
            inject_x += 6.0

        # 7. Orb (0–5)
        if not used_orb:
            orb_type = int(rng.choice([0, 1, 2, 3, 4, 5]))
            objs.append((OBJ_ORB, inject_x, base_y, float(orb_type), 0))
            inject_x += 6.0

        # 8. Dash orb (6–7)
        if not used_dash:
            dash_type = int(rng.choice([6, 7]))
            objs.append((OBJ_ORB, inject_x, base_y, float(dash_type), 0))
            inject_x += 6.0

        # 9. Teleport portal pair
        if not used_tele:
            color = int(rng.randint(0, 4))
            entry_x = inject_x
            exit_x  = inject_x + 25.0
            objs.append((OBJ_PORTAL_TELEPORT, entry_x, base_y, float(color), 0))
            objs.append((OBJ_PORTAL_TELEPORT, exit_x,  base_y, float(color), 0))
            inject_x = exit_x + 6.0

        # Update final level length
        final_len = inject_x + 20.0

        return sorted(objs, key=lambda o: o[1]), final_len
