# gd_constants.py

# === Object Types ===
OBJ_SPIKE = 0
OBJ_BLOCK = 1
OBJ_PORTAL_MODE = 2
OBJ_PORTAL_SPEED = 3
OBJ_PORTAL_GRAVITY = 4
OBJ_PORTAL_MIRROR = 5
OBJ_PORTAL_SIZE = 6
OBJ_PAD = 7
OBJ_ORB = 8
OBJ_PORTAL_TELEPORT = 9

# === Physics Params ===
BASE_SPEED = 10.4
GRAVITY_MAG = 50.0
JUMP_VEL_CUBE = [19.5, 16.0] # Normal, Mini
JUMP_VEL_ROBOT = [19.5, 16.0]

# === Maps ===
SPEED_MAP = {0: 0.85, 1: 1.0, 2: 1.3, 3: 1.6}
MODES = ["cube", "ship", "ball", "ufo", "wave", "robot", "spider"]


# === Encoding helpers (for obs) ===
OBJ_TYPE_MAX = OBJ_PORTAL_TELEPORT  # 9

ORB_TYPE_MAX = 7     # Engine supports up to 7 (including dash types).
PAD_TYPE_MAX = 3     # 0..3
TELEPORT_COLOR_MAX = 3  # 0..3

_MIN_SPEED = min(SPEED_MAP.values())
_MAX_SPEED = max(SPEED_MAP.values())
_SPEED_DEN = (_MAX_SPEED - _MIN_SPEED) if (_MAX_SPEED - _MIN_SPEED) != 0 else 1.0

def norm_obj_type(t: int) -> float:
    # Clamp raw_type to 0..1 to avoid numeric class scaling issues.
    t = max(0, min(int(t), OBJ_TYPE_MAX))
    return float(t) / float(OBJ_TYPE_MAX)


def encode_obj_param(obj, engine=None) -> float:
    """
    Return a semantically-meaningful param in [0,1] (or occasionally -1/1 for special cases),
    so the policy can learn: "see this object => what will happen".
    """
    otype = int(obj[0])
    param = obj[3] if len(obj) > 3 else 0.0
    extra = obj[4] if len(obj) > 4 else None

    # MODE portal: target mode is stored in obj[4]
    if otype == OBJ_PORTAL_MODE:
        try:
            tidx = MODES.index(str(extra))
        except Exception:
            tidx = 0
        return float(tidx) / float(len(MODES) - 1)

    # SPEED portal: obj[3] is speed_idx -> map to multiplier then normalize
    if otype == OBJ_PORTAL_SPEED:
        try:
            sp_idx = int(param)
        except Exception:
            sp_idx = 1
        mult = SPEED_MAP.get(sp_idx, 1.0)
        return float(mult - _MIN_SPEED) / float(_SPEED_DEN)

    # GRAVITY portal: obj[3] is +1 / -1
    if otype == OBJ_PORTAL_GRAVITY:
        g = 1 if float(param) > 0 else -1
        return 1.0 if g > 0 else 0.0  # 1=normal down, 0=up

    # SIZE portal: obj[3] is 0/1 (mini)
    if otype == OBJ_PORTAL_SIZE:
        return 1.0 if float(param) > 0.5 else 0.0

    # MIRROR portal: toggles scroll_dir (encode "target mirrored state" if engine is provided)
    if otype == OBJ_PORTAL_MIRROR:
        if engine is not None:
            cur_m = 1.0 if engine.scroll_dir < 0 else 0.0
            return 0.0 if cur_m > 0.5 else 1.0
        return 1.0

    # TELEPORT portal: obj[3] is color 0..3
    if otype == OBJ_PORTAL_TELEPORT:
        c = int(param) if str(param).isdigit() else 0
        c = max(0, min(c, TELEPORT_COLOR_MAX))
        return float(c) / float(TELEPORT_COLOR_MAX)

    # ORB: obj[3] is orb_type (0..7)
    if otype == OBJ_ORB:
        try:
            t = int(param)
        except Exception:
            t = 0
        t = max(0, min(t, ORB_TYPE_MAX))
        return float(t) / float(ORB_TYPE_MAX)

    # PAD: obj[3] is pad_type (0..3)
    if otype == OBJ_PAD:
        try:
            t = int(param)
        except Exception:
            t = 0
        t = max(0, min(t, PAD_TYPE_MAX))
        return float(t) / float(PAD_TYPE_MAX)

    # BLOCK/SPIKE: obj[3] is size/scale in generator; HF decoder uses 1.0.
    if otype in (OBJ_BLOCK, OBJ_SPIKE):
        s = float(param)
        s = max(0.0, min(s, 2.0))
        return s / 2.0

    return 0.0
