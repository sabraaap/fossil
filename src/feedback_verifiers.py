import re
from collections.abc import Callable
from itertools import permutations
from typing import Any, cast

import numpy as np
from essential_generators import DocumentGenerator
from lorem_text import lorem
from minigrid.core.constants import COLOR_NAMES
from minigrid.core.world_object import Box, Door, Key, Wall
from minigrid.envs.babyai.core.verifier import (
    LOC_NAMES,
    OBJ_TYPES,
    ActionInstr,
    AfterInstr,
    AndInstr,
    BeforeInstr,
    GoToInstr,
    ObjDesc,
    OpenInstr,
    PickupInstr,
    PutNextInstr,
    SeqInstr,
    pos_next_to,
)
from minigrid.minigrid_env import MiniGridEnv

from babyai_xgen.custom_levels.custom_level import CustomObjDesc
from src.settings import settings
from src.type_aliases import (
    Action,
    Article,
    CompletionLevel,
    Instruction,
    PortableObject,
    WorldObject,
)

np.random.seed(settings.global_seed)
RNG = np.random.default_rng(settings.global_seed)


# * We gloabbly define a feedback constant
NO_FEEDBACK = "No feedback available."
NO_INSTRS = "No instructions available."

# * These are elements of the BabyAI grammar not defined within BabyAI's codebase
SEQUENCE_CONSTRUCTORS = ["and", ", then", "after you"]
ACTION_WORDS = ["go to", "open", "pick up", "put"]

BABY_AI_WORDS = OBJ_TYPES + LOC_NAMES + COLOR_NAMES + ACTION_WORDS + SEQUENCE_CONSTRUCTORS

# Rule Feedback
# -------------


def get_front_cell(env: MiniGridEnv):
    front_pos = env.front_pos
    return env.grid.get(*front_pos)


def get_carrying(env: MiniGridEnv):
    return env.carrying


def facing_empty_cell(front_cell: WorldObject) -> bool:
    return front_cell is None


def facing_wall(front_cell: WorldObject) -> bool:
    return isinstance(front_cell, Wall)


def facing_door(front_cell: WorldObject) -> bool:
    return isinstance(front_cell, Door)


def facing_open_door(front_cell: WorldObject) -> bool:
    return facing_door(front_cell) and front_cell.is_open


def facing_closed_door(front_cell: WorldObject) -> bool:
    return facing_door(front_cell) and not front_cell.is_open and not front_cell.is_locked


def facing_locked_door(front_cell: WorldObject) -> bool:
    return isinstance(front_cell, Door) and front_cell.is_locked


def facing_box(front_cell: WorldObject) -> bool:
    return isinstance(front_cell, Box)


def facing_object(front_cell: WorldObject) -> bool:
    return (
        not front_cell.can_overlap()
        and not facing_closed_door(front_cell)
        and not facing_locked_door(front_cell)
        and not facing_wall(front_cell)
        and not facing_box(front_cell)
    )


def carrying_object(carrying: PortableObject | None) -> bool:
    return carrying is not None


def carrying_key(carrying: PortableObject | None) -> bool:
    return isinstance(carrying, Key)


def carrying_correct_key(front_cell: WorldObject, carrying: PortableObject | None) -> bool:
    if not carrying_key(carrying):
        return False
    carrying = cast(PortableObject, carrying)
    return carrying.color == front_cell.color


def is_valid_move_forward(front_cell: WorldObject) -> bool:
    return facing_empty_cell(front_cell) or facing_open_door(front_cell)


def is_valid_pickup(front_cell: WorldObject, carrying: PortableObject | None) -> bool:
    if front_cell and not carrying:
        return front_cell.can_pickup()
    return False


def is_valid_drop(front_cell: WorldObject, carrying: PortableObject | None) -> bool:
    return facing_empty_cell(front_cell) and carrying_object(carrying)


def is_valid_toggle(front_cell: WorldObject, carrying: PortableObject | None) -> bool:
    if front_cell:
        return (
            (facing_locked_door(front_cell) and carrying_correct_key(front_cell, carrying))
            or facing_closed_door(front_cell)
            or facing_box(front_cell)
        )
    return False


def get_move_forward_feedback(front_cell: WorldObject) -> tuple[str, bool]:
    if facing_locked_door(front_cell):
        return (
            "Not a good idea! You can't move forward here as the door in front of you is locked.",
            True,
        )
    if facing_closed_door(front_cell):
        return (
            "Not a good idea! You can't move forward here as the door in front of you is closed.",
            True,
        )
    if facing_wall(front_cell):
        return (
            "Not a good idea! You can't move forward while you're facing the wall.",
            True,
        )
    if facing_object(front_cell):
        return (
            "Not a good idea! You can't move forward here "
            + f"as there's a {front_cell.type} blocking the way."
        ), True
    return NO_FEEDBACK, False


def get_pickup_feedback(
    front_cell: WorldObject, carrying: PortableObject | None
) -> tuple[str, bool]:
    if carrying_object(carrying):
        return (
            "Not a good idea! You can't pick up another object while you're already carrying one.",
            True,
        )
    if facing_empty_cell(front_cell):
        return (
            "Not a good idea! There's nothing in front of you, and you can't pick up empty space.",
            True,
        )
    if facing_door(front_cell):
        return "Not a good idea! You can't pick up doors.", True
    if facing_wall(front_cell):
        return "Not a good idea! You can't pick up the wall.", True
    return NO_FEEDBACK, False


def get_drop_feedback(
    front_cell: WorldObject, carrying: PortableObject | None
) -> tuple[str, bool]:
    if not carrying_object(carrying):
        return ("Don't do that! You're not carrying any object so dropping has no effect."), True
    if facing_wall(front_cell):
        return (
            "Don't do that! You can't drop an object while you're facing the wall.",
            True,
        )
    if facing_door(front_cell):
        return (
            "Don't do that! You can't drop an object while you're facing a door.",
            True,
        )
    if facing_object(front_cell):
        return (
            "Don't do that! You can't drop an object on top of another object, and "
            + f"there's already a {front_cell.type} in front of you."
        ), True
    return NO_FEEDBACK, False


def get_toggle_feedback(
    front_cell: WorldObject, carrying: PortableObject | None
) -> tuple[str, bool]:
    if facing_empty_cell(front_cell):
        return (
            "That won't work here. There's nothing in front of you, and you can't open empty space.",
            True,
        )
    if facing_locked_door(front_cell):
        if not carrying_key(carrying):
            return "That won't work here. You're not carrying any key.", True
        if carrying_key(carrying) and not carrying_correct_key(front_cell, carrying):
            carrying = cast(Key, carrying)
            assert carrying is not None, "Carrying should be a key."
            return (
                f"That won't work here. You can't open a locked door without a key of the same color as the door. You're carrying a {carrying.color} key but the door is {front_cell.color}.",
                True,
            )
    if facing_wall(front_cell):
        return "That won't work here. You can't open the wall.", True
    if facing_object(front_cell):
        return f"That won't work here. You can't open {front_cell.type}s.", True
    return NO_FEEDBACK, False


def get_rule_feedback(action: Action, env: MiniGridEnv) -> tuple[str, bool]:
    front_cell = get_front_cell(env)
    carrying = get_carrying(env)
    if action == env.actions.forward and not is_valid_move_forward(front_cell):
        return get_move_forward_feedback(front_cell)
    if action == env.actions.toggle and not is_valid_toggle(front_cell, carrying):
        return get_toggle_feedback(front_cell, carrying)
    if action == env.actions.pickup and not is_valid_pickup(front_cell, carrying):
        return get_pickup_feedback(front_cell, carrying)
    if action == env.actions.drop and not is_valid_drop(front_cell, carrying):
        return get_drop_feedback(front_cell, carrying)
    return NO_FEEDBACK, False


# Task Feedback
# -------------


class GoNextToInstr(ActionInstr):
    def __init__(self, obj_move: WorldObject, obj_fixed: WorldObject) -> None:
        # super().__init__()
        self.desc_move = obj_move
        self.desc_fixed = obj_fixed

    def surface(self, env: MiniGridEnv) -> str:
        return "go next to " + self.desc_fixed.surface(env)

    def reset_verifier(self, env: MiniGridEnv) -> None:
        super().reset_verifier(env)
        self.desc_move.find_matching_objs(env)
        self.desc_fixed.find_matching_objs(env)
        self.front_pos = env.front_pos
        self.front_cell = env.grid.get(*self.front_pos)

    def verify_action(self, action: Action) -> str:
        if action in [
            self.env.actions.drop,
            self.env.actions.pickup,
            self.env.actions.toggle,
            self.env.actions.done,
        ]:
            return "continue"

        if self.env.carrying not in self.desc_move.obj_set:
            return "continue"

        pos_a = self.env.front_pos

        if self.front_cell is not None:
            return "continue"

        for pos_b in self.desc_fixed.obj_poss:
            if pos_next_to(pos_a, pos_b):
                return "success"

        return "continue"


def task_is_goto(instrs: Instruction | GoNextToInstr) -> bool:
    return isinstance(instrs, GoToInstr)


def task_is_go_next_to(instrs: Instruction | GoNextToInstr) -> bool:
    return isinstance(instrs, GoNextToInstr)


def task_is_open(instrs: Instruction | GoNextToInstr) -> bool:
    return isinstance(instrs, OpenInstr)


def task_is_unlock(instrs: Instruction | GoNextToInstr, door: Door) -> bool:
    return task_is_open(instrs) and door.is_locked


def task_is_pickup(instrs: Instruction | GoNextToInstr) -> bool:
    return isinstance(instrs, PickupInstr)


def task_is_putnext(instrs: Instruction | GoNextToInstr) -> bool:
    return isinstance(instrs, PutNextInstr)


def task_is_sequence(instrs: Instruction | GoNextToInstr) -> bool:
    return isinstance(instrs, SeqInstr)


def task_is_and(instrs: Instruction | GoNextToInstr) -> bool:
    return isinstance(instrs, AndInstr)


def task_is_before(instrs: Instruction | GoNextToInstr) -> bool:
    return isinstance(instrs, BeforeInstr)


def task_is_after(instrs: Instruction | GoNextToInstr) -> bool:
    return isinstance(instrs, AfterInstr)


def decompose_open_instrs(
    instrs: Instruction | GoNextToInstr, include_goto: bool = True
) -> list[ActionInstr]:
    if not include_goto:
        return [instrs]
    return [GoToInstr(instrs.desc), instrs]


def decompose_unlock_instrs(
    instrs, env: MiniGridEnv, include_goto: bool = True
) -> list[ActionInstr]:
    goto_key_instrs = GoToInstr(CustomObjDesc("key", instrs.desc.color))
    goto_key_instrs.reset_verifier(env)
    pickup_key_instrs = PickupInstr(CustomObjDesc("key", instrs.desc.color))
    pickup_key_instrs.reset_verifier(env)
    if not include_goto:
        return [pickup_key_instrs, instrs]
    return [
        goto_key_instrs,
        pickup_key_instrs,
        GoToInstr(instrs.desc),
        instrs,
    ]


def decompose_pickup_instrs(
    instrs: Instruction | GoNextToInstr, include_goto: bool = True
) -> list[ActionInstr]:
    if not include_goto:
        return [instrs]
    return [GoToInstr(instrs.desc), instrs]


def decompose_putnext_instrs(
    instrs: Instruction | GoNextToInstr,
    include_goto: bool = True,
    include_pickup: bool = True,
) -> list[ActionInstr]:
    if not include_goto:
        if not include_pickup:
            return [instrs]
        return [PickupInstr(instrs.desc_move), instrs]
    return [
        GoToInstr(instrs.desc_move),
        PickupInstr(instrs.desc_move),
        GoNextToInstr(instrs.desc_move, instrs.desc_fixed),
        instrs,
    ]


def get_specific_instr(
    instrs: Instruction,
    env: MiniGridEnv,
    include_goto: bool = True,
    include_pickup: bool = True,
) -> list[ActionInstr]:
    if task_is_goto(instrs):
        return [instrs]
    if task_is_open(instrs):
        door_pos = instrs.desc.obj_poss[0]
        door = env.grid.get(*door_pos)
        if task_is_unlock(instrs, door):
            return decompose_unlock_instrs(instrs, env, include_goto)
        return decompose_open_instrs(instrs, include_goto)
    if task_is_pickup(instrs):
        return decompose_pickup_instrs(instrs, include_goto)
    if task_is_putnext(instrs):
        return decompose_putnext_instrs(instrs, include_goto, include_pickup)
    return [instrs]


def flatten_permutations(permutations):
    converted_list = []
    for sublist in permutations:
        flattened_sublist = [item for inner_list in sublist for item in inner_list]
        converted_list.append(flattened_sublist)
    return converted_list


def get_subtasks(instrs: Instruction, env: MiniGridEnv) -> list[list[ActionInstr]]:
    slots: list = [[], []]
    if task_is_before(instrs) or task_is_after(instrs):
        first_instr = instrs.instr_a
        second_instr = instrs.instr_b

        # * We invert the order of the instructions in the "after" case
        if task_is_after(instrs):
            first_instr, second_instr = second_instr, first_instr

        if task_is_and(first_instr):
            slots[0].append(
                get_specific_instr(
                    first_instr.instr_a, env, include_goto=False, include_pickup=False
                )
            )
            slots[0].append(
                get_specific_instr(
                    first_instr.instr_b, env, include_goto=False, include_pickup=False
                )
            )
        else:
            slots[0].append(
                get_specific_instr(first_instr, env, include_goto=False, include_pickup=False)
            )

        if task_is_and(second_instr):
            slots[1].append(
                get_specific_instr(
                    second_instr.instr_a, env, include_goto=False, include_pickup=False
                )
            )
            slots[1].append(
                get_specific_instr(
                    second_instr.instr_b, env, include_goto=False, include_pickup=False
                )
            )
        else:
            slots[1].append(
                get_specific_instr(second_instr, env, include_goto=False, include_pickup=False)
            )

        first_perms = list(permutations(slots[0]))
        second_perms = list(permutations(slots[1]))

        comb_perms = [[*fp, *sp] for fp in first_perms for sp in second_perms]
        subtasks = flatten_permutations(comb_perms)
        return subtasks

    if task_is_and(instrs):
        slots[0].append(
            get_specific_instr(instrs.instr_a, env, include_goto=False, include_pickup=False)
        )
        slots[0].append(
            get_specific_instr(instrs.instr_b, env, include_goto=False, include_pickup=False)
        )
        perms = list(permutations(slots[0]))
        subtasks = flatten_permutations(perms)

        return subtasks

    subtasks = [get_specific_instr(instrs, env)]
    return subtasks


def is_goal(current_obj: WorldObject, goal_obj: ObjDesc) -> bool:
    return current_obj in goal_obj.obj_set


def is_next_to_goal(goal_poss, current_pos) -> bool:
    return any(pos_next_to(pos, current_pos) for pos in goal_poss)


def has_multiple_goals(goal_obj: ObjDesc) -> bool:
    if hasattr(goal_obj, "obj_set"):
        return len(goal_obj.obj_set) > 1
    return False


def get_article(goal_obj: ObjDesc) -> Article:
    if has_multiple_goals(goal_obj):
        return "a"
    return "the"


def get_completion_level(subtasks: list[ActionInstr]) -> CompletionLevel:
    if not subtasks:
        return ""
    return "a part of "


def get_difference(obj: ObjDesc, goal_obj: ObjDesc) -> tuple[str, int]:
    wrong_color = False
    if hasattr(goal_obj, "color") and goal_obj.color and obj.color:
        wrong_color = obj.color != goal_obj.color
    wrong_type = obj.type != goal_obj.type
    if wrong_color and wrong_type:
        return "color and type", 2
    if wrong_color and not wrong_type:
        return "color", 1
    if wrong_type and not wrong_color:
        return "type", 1
    return "location", 3


# * We define a function that returns a string representation of an object. We could use the surface method of the object, but we want to have more control over the string representation (such as returning a location when the object has no location attribute).
def get_object_string(obj: ObjDesc, is_goal: bool = True, goal_obj: ObjDesc | None = None) -> str:
    color_string = ""
    if (is_goal and obj.color) or (goal_obj and goal_obj.color):
        color_string = f"{obj.color} "
    type_string = "object "
    if (is_goal and obj.type) or (goal_obj and goal_obj.type):
        type_string = f"{obj.type} "
    location_string = ""
    if is_goal and hasattr(obj, "loc") and obj.loc:
        location_string = (
            f"on your {obj.loc}"
            if obj.loc in ["left", "right"]
            else ("behind you" if obj.loc == "behind" else "in front of you")
        )
    elif (
        goal_obj
        and hasattr(goal_obj, "loc")
        and goal_obj.loc
        and "location" in get_difference(obj, goal_obj)[0]
    ):
        # * If the goal object has a location, we set the location of all non-goal objects to the opposite of the goal object location.
        location_string = (
            "on your right"
            if goal_obj.loc == "left"
            else (
                "on your left"
                if goal_obj.loc == "right"
                else ("behind you" if goal_obj.loc == "front" else "in front of you")
            )
        )
    object_string = cast(str, get_article(obj) + " ") if is_goal else ("a" + " ")
    object_string += color_string
    object_string += type_string
    object_string += (location_string) if location_string else ""
    return object_string.rstrip()


def get_neighbouring_cells(env: MiniGridEnv, pos: tuple[int, int]) -> list[WorldObject]:
    neighbouring_cells: list = []
    for i in range(-1, 2):
        for j in range(-1, 2):
            # * We ignore diagonals and the cell itself
            if (i == 0 and j == 0) or (i != 0 and j != 0):
                continue
            neighbouring_pos = (pos[0] + i, pos[1] + j)
            if env.in_view(*neighbouring_pos):
                # * We try to get the neighbouring cell and if it is not a wall or a door, we add it to the list of neighbouring cells.
                try:
                    neighbouring_cell = env.grid.get(*neighbouring_pos)
                    if neighbouring_cell is not None and not isinstance(neighbouring_cell, Wall):
                        neighbouring_cells.append(neighbouring_cell)
                except AssertionError:
                    pass
    return neighbouring_cells


def get_closest_matching_neighbour(
    goal_obj: ObjDesc, neighbouring_cells: list[WorldObject]
) -> WorldObject | None:
    if neighbouring_cells is not None and len(neighbouring_cells) > 0:
        closest_match_in_neighbouring_cells: tuple[int, Any | None] = (
            cast(int, np.inf),
            None,
        )
        for object in neighbouring_cells:
            differences = get_difference(object, goal_obj)[1]
            if differences < closest_match_in_neighbouring_cells[0]:
                closest_match_in_neighbouring_cells = (differences, object)
        return closest_match_in_neighbouring_cells[1]

    return None


# * We define a list of phrases that can be used to provide negative feedback to the agent.

POS_EXLAMATIONS = [
    "Great job!",
    "Well done!",
    "Fantastic!",
    "Excellent!",
    "That's right!",
]

NEG_EXLAMATIONS1 = [
    "Oops!",
    "No!",
    "Nope!",
    "Uh-oh!",
    "Oh no!",
]

NEG_EXLAMATIONS2 = [
    "Not that one!",
    "Not like that!",
    "That's wrong!",
    "That's not right!",
    "That's incorrect!",
]

TASK_TYPE_TO_SENTENCE_START = {
    "goto": ["This is"],
    "open": ["You've opened"],
    "pickup": ["You've picked up"],
    "gonextto-1": ["You're next to"],
    "gonextto-2": ["You're holding"],
    "putnextto-1": ["You've put down"],
    "putnextto-2": ["You've put the object next to"],
}


def get_neg_feedback_strings(
    task_type: str,
    subinstrs: list[str],
    pop_from: int,
    current_obj: WorldObject,
    goal_obj: ObjDesc,
) -> dict[str, Any]:
    feedback_strings = {}
    feedback_strings["exclamation"] = (
        RNG.choice(NEG_EXLAMATIONS1) + " " + RNG.choice(NEG_EXLAMATIONS2)
    )
    feedback_strings["instruction"] = f"You're supposed to {subinstrs[pop_from]}."
    feedback_strings["explanation_outcome_of_action"] = (
        TASK_TYPE_TO_SENTENCE_START[task_type][0]
        + " "
        + f"{get_object_string(current_obj, False, goal_obj)}."
    )
    feedback_strings["explanation_difference_to_instruction"] = (
        f"This object has the wrong {get_difference(current_obj, goal_obj)[0]}."
    )
    return feedback_strings


def get_positive_feedback_strings(
    task_type: str,
    subtasks: list[ActionInstr],
    goal_obj_1: ObjDesc,
    goal_obj_2: ObjDesc | None = None,
) -> dict[str, Any]:
    feedback_strings = {}
    feedback_strings["exclamation"] = RNG.choice(POS_EXLAMATIONS)
    feedback_strings["completion_level"] = (
        f"You've completed {get_completion_level(subtasks)}your task"
    )
    if "next" not in task_type:
        feedback_strings["completed_task"] = (
            f"by {'going to' if task_type == 'goto' else ('opening' if task_type == 'open' else 'picking up')} {get_object_string(goal_obj_1)}."
        )
    elif task_type == "gonextto":
        feedback_strings["completed_task"] = (
            f"by going next to {get_object_string(goal_obj_2)} while carrying {get_object_string(goal_obj_1)}."
        )
    elif task_type == "putnext":
        feedback_strings["completed_task"] = (
            f"by putting {get_object_string(goal_obj_1)} next to {get_object_string(goal_obj_2)}."
        )
    return feedback_strings


def get_goto_subtask_feedback(
    front_cell: WorldObject,
    subtasks: list[ActionInstr],
    subinstrs: list[str],
    pop_from: int,
) -> tuple[str | dict[str, Any], bool, list[ActionInstr], list[str], ActionInstr]:
    goal_obj = subtasks[pop_from].desc
    feedback_string = ""
    feedback_string_dict = {}
    if not (facing_wall(front_cell) or facing_empty_cell(front_cell)):
        if is_goal(front_cell, goal_obj):
            subtasks.pop(pop_from)
            subinstrs.pop(pop_from)
            subtask_success = True
            feedback_string_dict = get_positive_feedback_strings(
                task_type="goto", subtasks=subtasks, goal_obj_1=goal_obj
            )
            subinstr = subinstrs[pop_from] if subtasks else NO_INSTRS
        else:
            subtask_success = False
            feedback_string_dict = get_neg_feedback_strings(
                task_type="goto",
                subinstrs=subinstrs,
                pop_from=pop_from,
                current_obj=front_cell,
                goal_obj=goal_obj,
            )
            subinstr = subinstrs[pop_from] if subtasks else NO_INSTRS
    else:
        subtask_success = False
        feedback_string = NO_FEEDBACK
        subinstr = NO_INSTRS

    return (
        feedback_string_dict or feedback_string,
        subtask_success,
        subtasks,
        subinstrs,
        subinstr,
    )


def get_open_subtask_feedback(
    front_cell: WorldObject,
    subtasks: list[ActionInstr],
    subinstrs: list[str],
    pop_from: int,
) -> tuple[str | dict[str, Any], bool, list[ActionInstr], list[str], ActionInstr]:
    goal_obj = subtasks[pop_from].desc
    feedback_string = ""
    feedback_string_dict = {}
    # * If the agent has taken a goal-related action, we check if the task is completed, and if so, we provide subtask-specific positive feedback.
    if facing_open_door(front_cell):
        if is_goal(front_cell, goal_obj):
            subtasks.pop(pop_from)
            subinstrs.pop(pop_from)
            subtask_success = True
            feedback_string_dict = get_positive_feedback_strings(
                task_type="open", subtasks=subtasks, goal_obj_1=goal_obj
            )
            subinstr = subinstrs[pop_from] if subtasks else NO_INSTRS
        else:
            subtask_success = False
            feedback_string_dict = get_neg_feedback_strings(
                task_type="open",
                subinstrs=subinstrs,
                pop_from=pop_from,
                current_obj=front_cell,
                goal_obj=goal_obj,
            )
            subinstr = subinstrs[pop_from] if subtasks else NO_INSTRS
    else:
        subtask_success = False
        feedback_string = NO_FEEDBACK
        subinstr = NO_INSTRS

    return (
        feedback_string_dict or feedback_string,
        subtask_success,
        subtasks,
        subinstrs,
        subinstr,
    )


def get_pickup_subtask_feedback(
    carrying: PortableObject | None,
    subtasks: list[ActionInstr],
    subinstrs: list[str],
    pop_from: int,
) -> tuple[str | dict[str, Any], bool, list[ActionInstr], list[str], ActionInstr]:
    goal_obj = subtasks[pop_from].desc
    feedback_string = ""
    feedback_string_dict = {}
    # * If the agent has taken a goal-related action, we check if the task is completed, and if so, we provide subtask-specific positive feedback.
    if carrying:
        if is_goal(carrying, goal_obj):
            subtasks.pop(pop_from)
            subinstrs.pop(pop_from)
            subtask_success = True
            feedback_string_dict = get_positive_feedback_strings(
                task_type="pickup", subtasks=subtasks, goal_obj_1=goal_obj
            )
            subinstr = subinstrs[pop_from] if subtasks else NO_INSTRS
        else:
            subtask_success = False
            feedback_string_dict = get_neg_feedback_strings(
                task_type="pickup",
                subinstrs=subinstrs,
                pop_from=pop_from,
                current_obj=carrying,
                goal_obj=goal_obj,
            )
            subinstr = subinstrs[pop_from] if subtasks else NO_INSTRS

    else:
        subtask_success = False
        feedback_string = NO_FEEDBACK
        subinstr = NO_INSTRS

    return (
        feedback_string_dict or feedback_string,
        subtask_success,
        subtasks,
        subinstrs,
        subinstr,
    )


def get_go_next_to_subtask_feedback(
    carrying: PortableObject | None,
    front_pos: tuple[int, int],
    front_cell: WorldObject,
    subtasks: list[ActionInstr],
    subinstrs: list[str],
    pop_from: int,
    neighbouring_cells: list[WorldObject],
) -> tuple[str | dict[str, Any], bool, list[ActionInstr], list[str], ActionInstr]:
    goal_obj_1 = subtasks[pop_from].desc_move
    goal_obj_2 = subtasks[pop_from].desc_fixed
    feedback_string = ""
    feedback_string_dict = {}
    if is_goal(carrying, goal_obj_1) and facing_empty_cell(front_cell):
        if is_next_to_goal(goal_obj_2.obj_poss, front_pos):
            subtasks.pop(pop_from)
            subinstrs.pop(pop_from)
            subtask_success = True
            feedback_string_dict = get_positive_feedback_strings(
                task_type="gonextto",
                subtasks=subtasks,
                goal_obj_1=goal_obj_1,
                goal_obj_2=goal_obj_2,
            )
            subinstr = subinstrs[pop_from] if subtasks else NO_INSTRS
        elif len(neighbouring_cells) > 0:
            subtask_success = False
            closest_matching_neighbour = get_closest_matching_neighbour(
                goal_obj_2, neighbouring_cells
            )
            feedback_string_dict = get_neg_feedback_strings(
                task_type="gonextto-1",
                subinstrs=subinstrs,
                pop_from=pop_from,
                current_obj=closest_matching_neighbour,
                goal_obj=goal_obj_2,
            )
            subinstr = subinstrs[pop_from] if subtasks else NO_INSTRS
        else:
            subtask_success = False
            feedback_string = NO_FEEDBACK
            subinstr = NO_INSTRS
    elif (
        carrying
        and not is_goal(carrying, goal_obj_1)
        and facing_empty_cell(front_cell)
        and is_next_to_goal(goal_obj_2.obj_poss, front_pos)
    ):
        subtask_success = False
        feedback_string_dict = get_neg_feedback_strings(
            task_type="gonextto-2",
            subinstrs=subinstrs,
            pop_from=pop_from,
            current_obj=carrying,
            goal_obj=goal_obj_1,
        )
        subinstr = subinstrs[pop_from] if subtasks else NO_INSTRS
    else:
        subtask_success = False
        feedback_string = NO_FEEDBACK
        subinstr = NO_INSTRS

    return (
        feedback_string_dict or feedback_string,
        subtask_success,
        subtasks,
        subinstrs,
        subinstr,
    )


def get_putnext_subtask_feedback(
    front_cell: WorldObject,
    front_pos: tuple[int, int],
    previous_step_carrying: PortableObject | None,
    subtasks: list[ActionInstr],
    subinstrs: list[str],
    pop_from: int,
    neighbouring_cells: list[WorldObject],
) -> tuple[str | dict[str, Any], bool, list[ActionInstr], list[str], ActionInstr]:
    goal_obj_1 = subtasks[pop_from].desc_move
    goal_obj_2 = subtasks[pop_from].desc_fixed
    feedback_string = ""
    feedback_string_dict = {}
    if not facing_wall(front_cell) and not facing_empty_cell(front_cell):
        if is_goal(front_cell, goal_obj_1) and previous_step_carrying == front_cell:
            if is_next_to_goal(goal_obj_2.obj_poss, front_pos):
                subtasks.pop(pop_from)
                subinstrs.pop(pop_from)
                subtask_success = True
                feedback_string_dict = get_positive_feedback_strings(
                    task_type="putnext",
                    subtasks=subtasks,
                    goal_obj_1=goal_obj_1,
                    goal_obj_2=goal_obj_2,
                )
                subinstr = subinstrs[pop_from] if subtasks else NO_INSTRS
            elif len(neighbouring_cells) > 0:
                subtask_success = False
                closest_matching_neighbour = get_closest_matching_neighbour(
                    goal_obj_2, neighbouring_cells
                )
                feedback_string_dict = get_neg_feedback_strings(
                    task_type="putnextto-1",
                    subinstrs=subinstrs,
                    pop_from=pop_from,
                    current_obj=closest_matching_neighbour,
                    goal_obj=goal_obj_2,
                )
                subinstr = subinstrs[pop_from] if subtasks else NO_INSTRS
            else:
                subtask_success = False
                feedback_string = NO_FEEDBACK
                subinstr = NO_INSTRS
        elif is_next_to_goal(goal_obj_2.obj_poss, front_pos) and not is_goal(
            front_cell, goal_obj_1
        ):
            subtask_success = False
            feedback_string_dict = get_neg_feedback_strings(
                task_type="putnextto-2",
                subinstrs=subinstrs,
                pop_from=pop_from,
                current_obj=front_cell,
                goal_obj=goal_obj_1,
            )
            subinstr = subinstrs[pop_from] if subtasks else NO_INSTRS
        else:
            subtask_success = False
            feedback_string = NO_FEEDBACK
            subinstr = NO_INSTRS
    else:
        subtask_success = False
        feedback_string = NO_FEEDBACK
        subinstr = NO_INSTRS

    return (
        feedback_string_dict or feedback_string,
        subtask_success,
        subtasks,
        subinstrs,
        subinstr,
    )


def get_task_feedback(
    action: Action,
    subtasks: list[list[ActionInstr]],
    subinstrs: list[list[str]],
    env: MiniGridEnv,
    previous_step_carrying: PortableObject | None,
    test_mode: bool = False,
    exclamation: bool = True,
    instruction: bool = True,
    explanation_outcome_of_action: bool = True,
    explanation_difference_to_instruction: bool = True,
) -> tuple[str, bool, list[list[ActionInstr]], list[list[str]], str]:
    new_subtasks = []
    new_subinstrs = []
    subtask_successes = []
    feedback_strings = []
    instruction_strings = []
    for subtask_stack, subinstr_stack in zip(subtasks, subinstrs, strict=True):
        if len(subtask_stack) == 0:
            continue
        pop_from = -1 if test_mode else 0
        current_subtask = subtask_stack[pop_from]
        # * Note that if the action is 'done' and the task is not completed, we return subtask-specific negative feedback. This is to mimic the agent 'asking' for (or 'requesting') feedback on its progress.
        if task_is_goto(
            current_subtask,
        ) and (action in (env.actions.left, env.actions.right, env.actions.forward)):
            (
                feedback_string,
                subtask_success,
                subtask_stack,
                subinstr_stack,
                instruction_string,
            ) = get_goto_subtask_feedback(
                get_front_cell(env),
                subtask_stack,
                subinstr_stack,
                pop_from,
            )
        elif task_is_go_next_to(current_subtask) and (
            action in (env.actions.left, env.actions.right, env.actions.forward)
        ):
            (
                feedback_string,
                subtask_success,
                subtask_stack,
                subinstr_stack,
                instruction_string,
            ) = get_go_next_to_subtask_feedback(
                get_carrying(env),
                env.front_pos,
                get_front_cell(env),
                subtask_stack,
                subinstr_stack,
                pop_from,
                get_neighbouring_cells(env, env.front_pos),
            )
        elif task_is_open(current_subtask) and action == env.actions.toggle:
            (
                feedback_string,
                subtask_success,
                subtask_stack,
                subinstr_stack,
                instruction_string,
            ) = get_open_subtask_feedback(
                get_front_cell(env),
                subtask_stack,
                subinstr_stack,
                pop_from,
            )
        elif task_is_pickup(current_subtask) and action == env.actions.pickup:
            (
                feedback_string,
                subtask_success,
                subtask_stack,
                subinstr_stack,
                instruction_string,
            ) = get_pickup_subtask_feedback(
                get_carrying(env),
                subtask_stack,
                subinstr_stack,
                pop_from,
            )
        elif task_is_putnext(current_subtask) and action == env.actions.drop:
            (
                feedback_string,
                subtask_success,
                subtask_stack,
                subinstr_stack,
                instruction_string,
            ) = get_putnext_subtask_feedback(
                get_front_cell(env),
                env.front_pos,
                previous_step_carrying,
                subtask_stack,
                subinstr_stack,
                pop_from,
                get_neighbouring_cells(env, env.front_pos),
            )
        else:
            (
                feedback_string,
                subtask_success,
                subtask_stack,
                subinstr_stack,
                instruction_string,
            ) = NO_FEEDBACK, False, subtask_stack, subinstr_stack, NO_INSTRS

        subtask_successes.append(subtask_success)
        new_subtasks.append(subtask_stack)
        new_subinstrs.append(subinstr_stack)
        feedback_strings.append(feedback_string)
        instruction_strings.append(instruction_string)

    if any(subtask_successes):
        pos_feedback_strings: dict = next(
            feedback
            for feedback, subtask_success in zip(feedback_strings, subtask_successes, strict=False)
            if subtask_success and isinstance(feedback, dict)
        )
        final_feedback_string = " ".join(
            feedback_string_elems for feedback_string_elems in pos_feedback_strings.values()
        )
        subtask_success = True
        subtasks = [
            new_subtasks
            for new_subtasks, subtask_success in zip(new_subtasks, subtask_successes, strict=False)
            if subtask_success
        ]
        subinstrs = [
            new_subinstrs
            for new_subinstrs, subtask_success in zip(
                new_subinstrs, subtask_successes, strict=False
            )
            if subtask_success
        ]
        instruction_strings = [
            instruction_string
            for instruction_string, subtask_success in zip(
                instruction_strings, subtask_successes, strict=False
            )
            if subtask_success
        ]
        instruction_string = (
            " or ".join(instruction_strings)
            if len(instruction_strings) > 1
            else instruction_strings[0]
        )

    else:
        neg_feedback_strings = [
            feedback for feedback in feedback_strings if feedback != NO_FEEDBACK
        ]
        if len(neg_feedback_strings) == 1:
            final_feedback_string = " ".join(
                feedback_string_elem
                for feedback_string_elem in cast(dict, neg_feedback_strings[0]).values()
            ).strip()
        elif len(neg_feedback_strings) > 1:
            feedback_string_exclamation = (
                cast(dict, neg_feedback_strings[0])["exclamation"] if exclamation else ""
            )
            feedback_string_instruction = (
                (
                    " or ".join(
                        [
                            cast(dict, feedback_string)["instruction"]
                            .replace("You're supposed to ", "")
                            .rstrip(".")
                            if i > 0
                            else cast(dict, feedback_string)["instruction"].rstrip(".")
                            for i, feedback_string in enumerate(neg_feedback_strings)
                        ]
                    )
                    + "."
                )
                if instruction
                else ""
            )
            feedback_string_explanation_outcome_of_action = (
                cast(dict, neg_feedback_strings[0])["explanation_outcome_of_action"]
                if explanation_outcome_of_action
                else ""
            )
            final_feedback_string = (
                feedback_string_exclamation
                + (" " if feedback_string_exclamation else "")
                + feedback_string_instruction
                + (" " if feedback_string_instruction else "")
                + feedback_string_explanation_outcome_of_action
            )
        else:
            final_feedback_string = NO_FEEDBACK
        subtask_success = False
        subtasks = new_subtasks
        instruction_strings = [
            instruction for instruction in instruction_strings if instruction != NO_INSTRS
        ]
        instruction_string = " or ".join(instruction_strings) if instruction_strings else NO_INSTRS
    return (
        final_feedback_string,
        subtask_success,
        subtasks,
        subinstrs,
        instruction_string,
    )


def random_feedback_wrapper(
    random_type: str,
    replace_only: bool,
    random_prob: float,
    random_cache: dict[str, Any],
    task_feedback_fn: Callable | None,
    rule_feedback_fn: Callable | None,
    **kwargs: dict,
) -> tuple[str, bool, list[ActionInstr], ActionInstr, str] | tuple[str, bool]:
    assert task_feedback_fn or rule_feedback_fn, (
        "Either task_feedback_fn or rule_feedback_fn must be provided."
    )
    assert not (task_feedback_fn and rule_feedback_fn), (
        "Only one of task_feedback_fn or rule_feedback_fn should be provided."
    )
    if task_feedback_fn:
        task_feedback, subgoal_success, subtasks, subinstrs, instrs = task_feedback_fn(**kwargs)
        # * We return random feedback / instructions only when at the given step, actual feedback would have been returned.
        if (replace_only and task_feedback != NO_FEEDBACK) or (
            not replace_only and RNG.random() < random_prob
        ):
            random_string = RNG.choice(random_cache[random_type])
            task_feedback = random_string
            instrs = random_string
        else:
            task_feedback = NO_FEEDBACK
            instrs = NO_INSTRS

        return task_feedback, subgoal_success, subtasks, subinstrs, instrs

    if rule_feedback_fn:
        action_failure: bool
        rule_feedback, action_failure = rule_feedback_fn(**kwargs)
        # * We return random feedback only when at the given step, actual feedback would have been returned.
        if (replace_only and rule_feedback != NO_FEEDBACK) or (
            not replace_only and RNG.random() < random_prob
        ):
            random_string = RNG.choice(random_cache[random_type])
            rule_feedback = random_string
        else:
            rule_feedback = NO_FEEDBACK
        return rule_feedback, action_failure
    raise Exception("Invalid feedback function provided.")


def get_random_feedback_cache() -> dict[str, Any]:
    english_sentence_generator = DocumentGenerator()
    cache: dict[str, Any] = {"english": [], "lorem": []}
    for _ in range(500):
        cache["english"].append(get_random_english_sentence(english_sentence_generator))
        cache["lorem"].append(get_lorem_sentence())
    return cache


def get_random_english_sentence(generator) -> str:
    # * Since the sentences generated by the generator are max 15 words long, we generate 1-4 sentences and concatenate them to form a longer sentence (more similar to our feedback).
    word_list = BABY_AI_WORDS
    sentences: list = []
    sentence_length = np.random.randint(1, 5)
    while len(sentences) < sentence_length:
        while any(word in BABY_AI_WORDS for word in word_list):
            contains_numerical = True
            while contains_numerical:
                sentence = generator.sentence()
                contains_numerical = any(char.isdigit() for char in sentence)
            word_list = set(re.sub(r"\W+", " ", sentence).lower().split())
        sentences.append(sentence)
    return " ".join(sentences)


def get_lorem_sentence() -> str:
    sentence = lorem.sentence()
    while len(sentence) > 150:
        sentence = lorem.sentence()
    return sentence
