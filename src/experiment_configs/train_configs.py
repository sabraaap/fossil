"""Training environment configurations used by FOSSIL."""

# RQ1
# ===

GoToSimilarDistsUniqueGoalStrictlyColorType: dict = {
    "action_kinds": ["goto"],
    "instr_kinds": ["action"],
    "distinguish_by": {
        "color": True,
        "type": True,
        "location": False,
        "strictly": ["color", "type"],
    },
    "exclude_objs": {
        "dist": [("ball", "yellow")],
        "goal": [("ball", "yellow")],
        "goal2": [],
    },
    "dists_include_similar": True,
    "duplicate_goals": False,
    "limit_max_steps": True,
}

GoToSimilarDistsUniqueGoalStrictlyOnlyColor: dict = {
    "action_kinds": ["goto"],
    "instr_kinds": ["action"],
    "distinguish_by": {
        "color": True,
        "type": False,
        "location": False,
        "strictly": ["color"],
    },
    "exclude_objs": {
        "dist": [(None, "yellow")],
        "goal": [(None, "yellow")],
        "goal2": [],
    },
    "dists_include_similar": True,
    "duplicate_goals": False,
    "limit_max_steps": True,
}

PickupSimilarDistsUniqueGoalStrictlyColorType: dict = {
    "action_kinds": ["pickup"],
    "instr_kinds": ["action"],
    "distinguish_by": {
        "color": True,
        "type": True,
        "location": False,
        "strictly": ["color", "type"],
    },
    "exclude_objs": {
        "dist": [("ball", "yellow")],
        "goal": [("ball", "yellow")],
        "goal2": [],
    },
    "dists_include_similar": True,
    "duplicate_goals": False,
    "limit_max_steps": True,
}

PickupSimilarDistsUniqueGoalStrictlyOnlyColor: dict = {
    "action_kinds": ["pickup"],
    "instr_kinds": ["action"],
    "distinguish_by": {
        "color": True,
        "type": False,
        "location": False,
        "strictly": ["color"],
    },
    "exclude_objs": {
        "dist": [(None, "yellow")],
        "goal": [(None, "yellow")],
        "goal2": [],
    },
    "dists_include_similar": True,
    "duplicate_goals": False,
    "limit_max_steps": True,
}

PutNextSimilarDistsUniqueGoalStrictlyColorType: dict = {
    "action_kinds": ["putnext"],
    "instr_kinds": ["action"],
    "distinguish_by": {
        "color": True,
        "type": True,
        "location": False,
        "strictly": ["color", "type"],
    },
    "exclude_objs": {
        "dist": [("ball", "yellow")],
        "goal": [("ball", "yellow")],
        "goal2": [("ball", "yellow")],
    },
    "dists_include_similar": True,
    "duplicate_goals": False,
    "avoid_overlapping_goals": False,
    "limit_max_steps": True,
}

PutNextSimilarDistsUniqueGoalStrictlyOnlyColor: dict = {
    "action_kinds": ["putnext"],
    "instr_kinds": ["action"],
    "distinguish_by": {
        "color": True,
        "type": False,
        "location": False,
        "strictly": ["color"],
    },
    "exclude_objs": {
        "dist": [(None, "yellow")],
        "goal": [(None, "yellow")],
        "goal2": [(None, "yellow")],
    },
    "dists_include_similar": True,
    "duplicate_goals": False,
    "avoid_overlapping_goals": False,
    "limit_max_steps": True,
}

# RQ2
# ===

# RQ2.A
# =====

GoToSimilarDistsUniqueGoalStrictlyLoc: dict = {
    "action_kinds": ["goto"],
    "instr_kinds": ["action"],
    "distinguish_by": {
        "color": True,
        "type": True,
        "location": True,
        "strictly": ["location"],
    },
    "exclude_locations": {
        "goal": ["left"],
        "goal2": [],
    },
    "dists_include_similar": True,
    "duplicate_goals": False,
    "limit_max_steps": True,
}

PickupSimilarDistsUniqueGoalStrictlyLoc: dict = {
    "action_kinds": ["pickup"],
    "instr_kinds": ["action"],
    "distinguish_by": {
        "color": True,
        "type": True,
        "location": True,
        "strictly": ["location"],
    },
    "exclude_locations": {
        "goal": ["left"],
        "goal2": [],
    },
    "dists_include_similar": True,
    "duplicate_goals": False,
    "limit_max_steps": True,
}

PutNextSimilarDistsUniqueGoalStrictlyLoc: dict = {
    "action_kinds": ["putnext"],
    "instr_kinds": ["action"],
    "distinguish_by": {
        "color": True,
        "type": True,
        "location": True,
        "strictly": ["location"],
    },
    "exclude_locations": {
        "goal": ["left"],
        "goal2": ["left"],
    },
    "dists_include_similar": True,
    "duplicate_goals": False,
    "avoid_overlapping_goals": False,
    "multiple_locations": False,
    "limit_max_steps": True,
}

# RQ2.B
# =====

PickupS12: dict = {
    "room_size": 12,
    "num_objs": 12,
    "action_kinds": ["pickup"],
    "instr_kinds": ["action"],
    "only_objs": {
        "dist": [("ball", "grey")],
        "goal": [],
        "goal2": [],
    },
    "duplicate_goals": False,
    "limit_max_steps": True,
}

PickupEasySeqAnd: dict = {
    "room_size": 12,
    "num_objs": 12,
    "action_kinds": ["pickup"],
    "instr_kinds": ["and"],
    "seq_complexity": ["low"],
    "only_objs": {
        "dist": [("ball", "grey")],
        "goal": [],
        "goal2": [],
    },
    "duplicate_goals": False,
    "limit_max_steps": True,
}

PickupEasySeqBefore: dict = {
    "room_size": 12,
    "num_objs": 12,
    "action_kinds": ["pickup"],
    "instr_kinds": ["before"],
    "seq_complexity": ["low"],
    "only_objs": {
        "dist": [("ball", "grey")],
        "goal": [],
        "goal2": [],
    },
    "duplicate_goals": False,
    "limit_max_steps": True,
}

PickupEasySeqAfter: dict = {
    "room_size": 12,
    "num_objs": 12,
    "action_kinds": ["pickup"],
    "instr_kinds": ["after"],
    "seq_complexity": ["low"],
    "only_objs": {
        "dist": [("ball", "grey")],
        "goal": [],
        "goal2": [],
    },
    "duplicate_goals": False,
    "limit_max_steps": True,
}

# RQ3
# ===

# Single Room
# -----------

Pickup: dict = {
    "action_kinds": ["pickup"],
    "instr_kinds": ["action"],
    "only_objs": {
        "dist": [("ball", "grey")],
        "goal": [],
        "goal2": [],
    },
    "duplicate_goals": False,
    "limit_max_steps": True,
}

# Maze (walls/open doors)
# -----------------------

PickupMaze1X2: dict = {
    "num_cols": 2,
    "num_objs": 4,
    "action_kinds": ["pickup"],
    "instr_kinds": ["action"],
    "only_objs": {
        "dist": [("ball", "grey")],
        "goal": [],
        "goal2": [],
    },
    "goal_room_same_as_start": False,
    "all_doors_open": True,
    "duplicate_goals": False,
    "limit_max_steps": True,
}

PickupMaze2X2: dict = {
    "num_rows": 2,
    "num_cols": 2,
    "action_kinds": ["pickup"],
    "instr_kinds": ["action"],
    "only_objs": {
        "dist": [("ball", "grey")],
        "goal": [],
        "goal2": [],
    },
    "goal_room_same_as_start": False,
    "all_doors_open": True,
    "duplicate_goals": False,
    "limit_max_steps": True,
}


# Maze (walls/blocked goal path)
# ------------------------------

PickupMaze1X2Blocked: dict = {
    "num_cols": 2,
    "num_objs": 4,
    "action_kinds": ["pickup"],
    "instr_kinds": ["action"],
    "only_objs": {
        "dist": [("ball", "grey")],
        "goal": [],
        "goal2": [],
    },
    "goal_room_same_as_start": False,
    "all_doors_open": True,
    "unblocking": "strictly",
    "duplicate_goals": False,
    "limit_max_steps": True,
}

PickupMaze2X2Blocked: dict = {
    "num_rows": 2,
    "num_cols": 2,
    "action_kinds": ["pickup"],
    "instr_kinds": ["action"],
    "only_objs": {
        "dist": [("ball", "grey")],
        "goal": [],
        "goal2": [],
    },
    "goal_room_same_as_start": False,
    "all_doors_open": True,
    "unblocking": "strictly",
    "duplicate_goals": False,
    "limit_max_steps": True,
}


# Maze (walls/closed doors)
# -------------------------

PickupMaze1X2DoorsClosed: dict = {
    "num_cols": 2,
    "num_objs": 4,
    "action_kinds": ["pickup"],
    "instr_kinds": ["action"],
    "only_objs": {
        "dist": [("ball", "grey")],
        "goal": [],
        "goal2": [],
    },
    "goal_room_same_as_start": False,
    "duplicate_goals": False,
    "limit_max_steps": True,
}

PickupMaze2X2DoorsClosed: dict = {
    "num_rows": 2,
    "num_cols": 2,
    "action_kinds": ["pickup"],
    "instr_kinds": ["action"],
    "only_objs": {
        "dist": [("ball", "grey")],
        "goal": [],
        "goal2": [],
    },
    "goal_room_same_as_start": False,
    "duplicate_goals": False,
    "limit_max_steps": True,
}

# Maze (walls/locked doors)
# -------------------------

PickupMaze1X2DoorsLocked: dict = {
    "num_cols": 2,
    "num_objs": 4,
    "action_kinds": ["pickup"],
    "instr_kinds": ["action"],
    "only_objs": {
        "dist": [("ball", "grey")],
        "goal": [],
        "goal2": [],
    },
    "goal_room_same_as_start": False,
    "implicit_unlocking": "strictly",
    "duplicate_goals": False,
    "limit_max_steps": True,
}

PickupMaze2X2DoorsLocked: dict = {
    "num_rows": 2,
    "num_cols": 2,
    "action_kinds": ["pickup"],
    "instr_kinds": ["action"],
    "only_objs": {
        "dist": [("ball", "grey")],
        "goal": [],
        "goal2": [],
    },
    "goal_room_same_as_start": False,
    "implicit_unlocking": "strictly",
    "duplicate_goals": False,
    "limit_max_steps": True,
}
