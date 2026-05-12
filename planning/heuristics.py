from __future__ import annotations

from planning.pddl import Action, ActionSchema, State, Objects, get_all_groundings, is_applicable

# IA note:
# - Initial version: heuristic functions were placeholders.
# - Prompt used: implement Point 4 heuristics generically for the SAR planning domain.
# - Final version: exact set-cover heuristic for ignore-preconditions and
#   greedy delete-relaxation hill-climbing for ignore-delete-lists.

_GROUNDINGS_CACHE: dict[tuple[int, int], list[Action]] = {}


def _get_groundings_cached(domain: list[ActionSchema], objects: Objects) -> list[Action]:
    cache_key = (id(domain), id(objects))
    if cache_key not in _GROUNDINGS_CACHE:
        _GROUNDINGS_CACHE[cache_key] = get_all_groundings(domain, objects)
    return _GROUNDINGS_CACHE[cache_key]


def nullHeuristic(
    state: State,
    goal: State,
    domain: list[ActionSchema],
    objects: Objects,
) -> float:
    """Trivial heuristic — always returns 0 (equivalent to uniform-cost search)."""
    return 0


# ---------------------------------------------------------------------------
# Punto 4a – Ignore-Preconditions Heuristic
# ---------------------------------------------------------------------------


def ignorePreconditionsHeuristic(
    state: State,
    goal: State,
    domain: list[ActionSchema],
    objects: Objects,
) -> float:
    """
    Estimate the number of actions needed to satisfy all goal fluents,
    ignoring all action preconditions.

    With no preconditions, any action can be applied at any time.
    Each action can satisfy all goal fluents in its add_list in one step.
    The minimum number of actions to cover all unsatisfied goal fluents is
    a lower bound on the true plan length → this heuristic is admissible.

    Algorithm (greedy set cover):
      1. Compute unsatisfied = goal − state  (fluents still needed).
      2. Ground all actions ignoring preconditions and collect their add_lists.
      3. Greedily pick the action whose add_list covers the most unsatisfied fluents.
      4. Repeat until all fluents are covered; count the actions used.

    Tip: frozenset supports set difference (-) and intersection (&).
         You only need to ground actions once per call (use get_applicable_actions
         with the initial state, or generate all groundings regardless of state).
         Remember: with no preconditions, every grounding is "applicable".
    """
    ### Your code here ###
    unsatisfied = goal - state
    if not unsatisfied:
        return 0

    goal_fluents = tuple(unsatisfied)
    goal_index = {fluent: idx for idx, fluent in enumerate(goal_fluents)}
    action_masks: list[int] = []

    for action in _get_groundings_cached(domain, objects):
        mask = 0
        for fluent in action.add_list & unsatisfied:
            mask |= 1 << goal_index[fluent]
        if mask:
            action_masks.append(mask)

    target_mask = (1 << len(goal_fluents)) - 1
    if not action_masks:
        return float("inf")

    best_steps = [float("inf")] * (target_mask + 1)
    best_steps[0] = 0

    for covered_mask in range(target_mask + 1):
        current_steps = best_steps[covered_mask]
        if current_steps == float("inf"):
            continue
        for action_mask in action_masks:
            next_mask = covered_mask | action_mask
            if current_steps + 1 < best_steps[next_mask]:
                best_steps[next_mask] = current_steps + 1

    return best_steps[target_mask]
    ### End of your code ###


# ---------------------------------------------------------------------------
# Punto 4b – Ignore-Delete-Lists Heuristic
# ---------------------------------------------------------------------------


def ignoreDeleteListsHeuristic(
    state: State,
    goal: State,
    domain: list[ActionSchema],
    objects: Objects,
) -> float:
    """
    Estimate the plan cost by solving a relaxed problem where no action
    has a delete list (effects never remove fluents from the state).

    In this monotone relaxation, the state only grows over time (fluents are
    never removed), so hill-climbing always makes progress and cannot loop.

    Algorithm (hill-climbing on the relaxed problem):
      1. Start from the current state with a relaxed (monotone) apply function.
      2. At each step, pick the grounded action that adds the most unsatisfied
         goal fluents (greedy hill-climbing).
      3. Count steps until all goal fluents are satisfied (or until no progress).

    Tip: In the relaxed problem, apply_action never removes fluents.
         You can implement this by treating del_list as empty for all actions.
         Use get_applicable_actions to enumerate applicable grounded actions at
         each step (preconditions still apply in the relaxed model).
    """
    ### Your code here ###
    relaxed_state = state
    steps = 0

    while not goal.issubset(relaxed_state):
        unsatisfied = goal - relaxed_state
        best_action = None
        best_gain = 0

        for action in _get_groundings_cached(domain, objects):
            if not is_applicable(relaxed_state, action):
                continue
            gain = len(action.add_list & unsatisfied)
            if gain > best_gain:
                best_gain = gain
                best_action = action

        if best_action is None or best_gain == 0:
            return float("inf")

        # Relaxed application: keep all existing fluents and only add new ones.
        relaxed_state = relaxed_state | best_action.add_list
        steps += 1

    return steps
    ### End of your code ###
