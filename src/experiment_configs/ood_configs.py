"""Out-of-distribution environment configurations used by FOSSIL."""

# RQ1
# ===


GoToSimilarDistsUniqueGoalStrictlyColorTypeOOD: dict = {
    "action_kinds": ["goto"],
    "instr_kinds": ["action"],
    "distinguish_by": {
        "color": True,
        "type": True,
        "location": False,
        "strictly": ["color", "type"],
    },
    "only_objs": {
        "dist": [],
        "goal": [("ball", "yellow")],
        "goal2": [],
    },
    "dists_include_similar": True,
    "duplicate_goals": False,
    "limit_max_steps": True,
}

GoToSimilarDistsUniqueGoalStrictlyOnlyColorOOD: dict = {
    "action_kinds": ["goto"],
    "instr_kinds": ["action"],
    "distinguish_by": {
        "color": True,
        "type": False,
        "location": False,
        "strictly": ["color"],
    },
    "only_objs": {
        "dist": [],
        "goal": [(None, "yellow")],
        "goal2": [],
    },
    "dists_include_similar": True,
    "duplicate_goals": False,
    "limit_max_steps": True,
}

PickupSimilarDistsUniqueGoalStrictlyColorTypeOOD: dict = {
    "action_kinds": ["pickup"],
    "instr_kinds": ["action"],
    "distinguish_by": {
        "color": True,
        "type": True,
        "location": False,
        "strictly": ["color", "type"],
    },
    "only_objs": {
        "dist": [],
        "goal": [("ball", "yellow")],
        "goal2": [],
    },
    "dists_include_similar": True,
    "duplicate_goals": False,
    "limit_max_steps": True,
}

PickupSimilarDistsUniqueGoalStrictlyOnlyColorOOD: dict = {
    "action_kinds": ["pickup"],
    "instr_kinds": ["action"],
    "distinguish_by": {
        "color": True,
        "type": False,
        "location": False,
        "strictly": ["color"],
    },
    "only_objs": {
        "dist": [],
        "goal": [(None, "yellow")],
        "goal2": [],
    },
    "dists_include_similar": True,
    "duplicate_goals": False,
    "limit_max_steps": True,
}

PutNextSimilarDistsUniqueGoalStrictlyColorTypeOOD1: dict = {
    "action_kinds": ["putnext"],
    "instr_kinds": ["action"],
    "distinguish_by": {
        "color": True,
        "type": True,
        "location": False,
        "strictly": ["color", "type"],
    },
    "only_objs": {
        "dist": [],
        "goal": [],
        "goal2": [("ball", "yellow")],
    },
    "dists_include_similar": True,
    "duplicate_goals": False,
    "avoid_overlapping_goals": False,
    "limit_max_steps": True,
}

PutNextSimilarDistsUniqueGoalStrictlyColorTypeOOD2: dict = {
    "action_kinds": ["putnext"],
    "instr_kinds": ["action"],
    "distinguish_by": {
        "color": True,
        "type": True,
        "location": False,
        "strictly": ["color", "type"],
    },
    "only_objs": {
        "dist": [],
        "goal": [("ball", "yellow")],
        "goal2": [],
    },
    "dists_include_similar": True,
    "duplicate_goals": False,
    "avoid_overlapping_goals": False,
    "limit_max_steps": True,
}

PutNextSimilarDistsUniqueGoalStrictlyOnlyColorOOD1: dict = {
    "action_kinds": ["putnext"],
    "instr_kinds": ["action"],
    "distinguish_by": {
        "color": True,
        "type": False,
        "location": False,
        "strictly": ["color"],
    },
    "only_objs": {
        "dist": [],
        "goal": [(None, "yellow")],
        "goal2": [],
    },
    "dists_include_similar": True,
    "duplicate_goals": False,
    "avoid_overlapping_goals": False,
    "limit_max_steps": True,
}

PutNextSimilarDistsUniqueGoalStrictlyOnlyColorOOD2: dict = {
    "action_kinds": ["putnext"],
    "instr_kinds": ["action"],
    "distinguish_by": {
        "color": True,
        "type": False,
        "location": False,
        "strictly": ["color"],
    },
    "only_objs": {
        "dist": [],
        "goal": [],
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

# OOD type 1 (unseen location)
# ----------------------------

GoToSimilarDistsUniqueGoalStrictlyLocOOD: dict = {
    "room_size": 12,
    "num_objs": 12,
    "action_kinds": ["goto"],
    "instr_kinds": ["action"],
    "distinguish_by": {
        "color": True,
        "type": True,
        "location": True,
        "strictly": ["location"],
    },
    "only_locations": {
        "goal": ["left"],
        "goal2": [],
    },
    "dists_include_similar": True,
    "duplicate_goals": False,
    "limit_max_steps": True,
}

PickupSimilarDistsUniqueGoalStrictlyLocOOD: dict = {
    "room_size": 12,
    "num_objs": 12,
    "action_kinds": ["pickup"],
    "instr_kinds": ["action"],
    "distinguish_by": {
        "color": True,
        "type": True,
        "location": True,
        "strictly": ["location"],
    },
    "only_locations": {
        "goal": ["left"],
        "goal2": [],
    },
    "dists_include_similar": True,
    "duplicate_goals": False,
    "limit_max_steps": True,
}

PutNextSimilarDistsUniqueGoalStrictlyLocOOD: dict = {
    "room_size": 12,
    "num_objs": 12,
    "action_kinds": ["putnext"],
    "instr_kinds": ["action"],
    "distinguish_by": {
        "color": True,
        "type": True,
        "location": True,
        "strictly": ["location"],
    },
    "only_locations": {
        "goal": ["left"],
        "goal2": [],
    },
    "dists_include_similar": True,
    "duplicate_goals": False,
    "avoid_overlapping_goals": False,
    "multiple_locations": False,
    "limit_max_steps": True,
}

PutNextSimilarDistsUniqueGoalStrictlyLocOOD2: dict = {
    "room_size": 12,
    "num_objs": 12,
    "action_kinds": ["putnext"],
    "instr_kinds": ["action"],
    "distinguish_by": {
        "color": True,
        "type": True,
        "location": True,
        "strictly": ["location"],
    },
    "only_locations": {
        "goal": [],
        "goal2": ["left"],
    },
    "dists_include_similar": True,
    "duplicate_goals": False,
    "avoid_overlapping_goals": False,
    "multiple_locations": False,
    "limit_max_steps": True,
}

# OOD type 2 (multiple locations)
# -------------------------------

GoToEasySeqAndSimilarDistsUniqueGoalStrictlyLocMultipleLocs: dict = {
    "room_size": 12,
    "num_objs": 12,
    "action_kinds": ["goto"],
    "instr_kinds": ["and"],
    "seq_complexity": ["low"],
    "distinguish_by": {
        "color": True,
        "type": True,
        "location": True,
        "strictly": ["location"],
    },
    "dists_include_similar": True,
    "duplicate_goals": False,
    "multiple_locations": "strictly",
    "limit_max_steps": True,
}

PickupEasySeqAndSimilarDistsUniqueGoalStrictlyLocMultipleLocs: dict = {
    "room_size": 12,
    "num_objs": 12,
    "action_kinds": ["pickup"],
    "instr_kinds": ["and"],
    "seq_complexity": ["low"],
    "distinguish_by": {
        "color": True,
        "type": True,
        "location": True,
        "strictly": ["location"],
    },
    "dists_include_similar": True,
    "duplicate_goals": False,
    "multiple_locations": "strictly",
    "limit_max_steps": True,
}

PutNextSimilarDistsUniqueGoalStrictlyLocMultipleLocs: dict = {
    "room_size": 12,
    "num_objs": 12,
    "action_kinds": ["putnext"],
    "instr_kinds": ["action"],
    "distinguish_by": {
        "color": True,
        "type": True,
        "location": True,
        "strictly": ["location"],
    },
    "dists_include_similar": True,
    "duplicate_goals": False,
    "avoid_overlapping_goals": False,
    "multiple_locations": "strictly",
    "limit_max_steps": True,
}

PutNextEasySeqAndSimilarDistsUniqueGoalStrictlyLocMultipleLocs: dict = {
    "room_size": 12,
    "num_objs": 12,
    "action_kinds": ["putnext"],
    "instr_kinds": ["and"],
    "seq_complexity": ["low"],
    "distinguish_by": {
        "color": True,
        "type": True,
        "location": True,
        "strictly": ["location"],
    },
    "dists_include_similar": True,
    "duplicate_goals": False,
    "avoid_overlapping_goals": False,
    "multiple_locations": "strictly",
    "limit_max_steps": True,
}

# RQ2.B
# =====

PickupMediumSeqBefore: dict = {
    "room_size": 12,
    "num_objs": 12,
    "action_kinds": ["pickup"],
    "instr_kinds": ["before"],
    "seq_complexity": ["medium"],
    "only_objs": {
        "dist": [("ball", "grey")],
        "goal": [],
        "goal2": [],
    },
    "duplicate_goals": False,
    "limit_max_steps": True,
}

PickupMediumSeqAfter: dict = {
    "room_size": 12,
    "num_objs": 12,
    "action_kinds": ["pickup"],
    "instr_kinds": ["after"],
    "seq_complexity": ["medium"],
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

# (Rule feedback only)

# More distractors
# ----------------

PickupN16: dict = {
    "num_objs": 16,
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

PickupMaze2X3: dict = {
    "num_rows": 2,
    "num_cols": 3,
    "num_objs": 12,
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

PickupMaze3X3: dict = {
    "num_rows": 3,
    "num_cols": 3,
    "num_objs": 18,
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

PickupMaze2X3Blocked: dict = {
    "num_rows": 2,
    "num_cols": 3,
    "num_objs": 12,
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

PickupMaze3X3Blocked: dict = {
    "num_rows": 3,
    "num_cols": 3,
    "num_objs": 18,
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

PickupMaze2X3DoorsClosed: dict = {
    "num_rows": 2,
    "num_cols": 3,
    "num_objs": 12,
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

PickupMaze3X3DoorsClosed: dict = {
    "num_rows": 3,
    "num_cols": 3,
    "num_objs": 18,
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

PickupMaze2X3DoorsLocked: dict = {
    "num_rows": 2,
    "num_cols": 3,
    "num_objs": 12,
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

PickupMaze3X3DoorsLocked: dict = {
    "num_rows": 3,
    "num_cols": 3,
    "num_objs": 18,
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

# Maze (walls/locked doors and blocked goal path)
# -----------------------------------------------

PickupMaze1X2DoorsLockedBlocked: dict = {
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
    "unblocking": "strictly",
    "duplicate_goals": False,
    "limit_max_steps": True,
}

PickupMaze2X2DoorsLockedBlocked: dict = {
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
    "unblocking": "strictly",
    "duplicate_goals": False,
    "limit_max_steps": True,
}
