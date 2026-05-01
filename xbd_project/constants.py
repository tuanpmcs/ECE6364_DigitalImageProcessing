from __future__ import annotations

CLASS_NAMES = ["background", "no-damage", "minor-damage", "major-damage", "destroyed"]
CLASS_COLORS = {
    0: (0, 0, 0),
    1: (65, 182, 196),
    2: (255, 215, 0),
    3: (255, 140, 0),
    4: (220, 20, 60),
}

RAW_LABEL_TO_ID = {
    "background": 0,
    "no-damage": 1,
    "undamaged": 1,
    "no_damage": 1,
    "minor-damage": 2,
    "minor_damage": 2,
    "major-damage": 3,
    "major_damage": 3,
    "destroyed": 4,
    "un-classified": 1,
    "unclassified": 1,
    "un_classified": 1,
}

ALLOWED_MASK_VALUES = set(range(5))
