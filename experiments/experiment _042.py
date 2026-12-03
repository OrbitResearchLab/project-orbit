import random
import copy
import math
from collections import deque

# ============================================================
# PROJECT ORBIT — EXPERIMENT 042
# CORRECTED FINAL ROBUSTNESS AND GENERALISATION TEST
# ============================================================

GRID = 5
START = (0, 0)
GOAL = (4, 4)

ALPHA = 0.1
GAMMA = 0.9
EPSILON = 0.2

GOAL_REWARD = 20
MOVE_REWARD = -1
COLLISION_REWARD = -3

NUM_SEQUENCES = 10
RUNS_PER_SEQUENCE = 20

PRETRAIN_EPISODES = 1500
MAX_PRETRAIN_EPISODES = 4000

MAX_ADAPT_EPISODES = 300
CHECKPOINT_INTERVAL = 5
EVAL_EPISODES = 30

RECOVERY_THRESHOLD = 90.0
MAX_STEPS = 100

ACTIONS = [
    (-1, 0),
    (1, 0),
    (0, -1),
    (0, 1)
]

ACTION_NAMES = ["UP", "DOWN", "LEFT", "RIGHT"]

MASTER_SEED = 42042

PHASE_SEQUENCE = ["A", "B", "C", "A", "D", "B"]

STRATEGIES = [
    "RETAIN",
    "RESET",
    "Q_LEARNING_ONLY",
    "BFS_GUIDED_REPAIR"
]


# ============================================================
# 1. MAZE UTILITIES
# ============================================================

def inside_grid(state):
    r, c = state
    return 0 <= r < GRID and 0 <= c < GRID


def get_next_state(state, action, walls):
    dr, dc = ACTIONS[action]

    next_state = (
        state[0] + dr,
        state[1] + dc
    )

    if not inside_grid(next_state):
        return state, COLLISION_REWARD, False

    if next_state in walls:
        return state, COLLISION_REWARD, False

    if next_state == GOAL:
        return next_state, GOAL_REWARD, True

    return next_state, MOVE_REWARD, False


def shortest_route(walls):
    queue = deque([START])
    parent = {START: None}

    while queue:
        current = queue.popleft()

        if current == GOAL:
            break

        for action in range(4):
            nxt, _, _ = get_next_state(
                current, action, walls
            )

            if nxt == current:
                continue

            if nxt not in parent:
                parent[nxt] = current
                queue.append(nxt)

    if GOAL not in parent:
        return None

    route = []
    current = GOAL

    while current is not None:
        route.append(current)
        current = parent[current]

    route.reverse()
    return route


def shortest_route_count(walls):
    queue = deque([START])

    distance = {START: 0}
    ways = {START: 1}

    while queue:
        current = queue.popleft()

        for action in range(4):
            nxt, _, _ = get_next_state(
                current, action, walls
            )

            if nxt == current:
                continue

            new_distance = distance[current] + 1

            if nxt not in distance:
                distance[nxt] = new_distance
                ways[nxt] = ways[current]
                queue.append(nxt)

            elif distance[nxt] == new_distance:
                ways[nxt] += ways[current]

    return ways.get(GOAL, 0)


def make_maze(walls):
    walls = frozenset(walls)

    route = shortest_route(walls)

    if route is None:
        return None

    return {
        "walls": walls,
        "route": route,
        "route_length": len(route) - 1,
        "obstacles": len(walls),
        "route_count": shortest_route_count(walls)
    }


# ============================================================
# 2. GENERATE GLOBALLY UNIQUE ENVIRONMENT FAMILIES
# ============================================================

def generate_sequence_families(seed):
    rng = random.Random(seed)

    available_cells = [
        (r, c)
        for r in range(GRID)
        for c in range(GRID)
        if (r, c) not in (START, GOAL)
    ]

    families = []

    # This set is shared across ALL families.
    # It prevents duplicate maze layouts globally.
    globally_used_layouts = set()

    for sequence_number in range(NUM_SEQUENCES):

        family = {}

        for label in ["A", "B", "C", "D"]:

            accepted = False

            for attempt in range(50000):

                obstacle_count = rng.randint(5, 9)

                walls = frozenset(
                    rng.sample(
                        available_cells,
                        obstacle_count
                    )
                )

                if walls in globally_used_layouts:
                    continue

                maze = make_maze(walls)

                if maze is None:
                    continue

                if not 8 <= maze["route_length"] <= 12:
                    continue

                if maze["route_count"] > 20:
                    continue

                globally_used_layouts.add(walls)
                family[label] = maze

                accepted = True
                break

            if not accepted:
                raise RuntimeError(
                    "Could not generate enough globally "
                    "unique valid mazes. Increase attempt limit."
                )

        families.append(family)

    return families, len(globally_used_layouts)


# ============================================================
# 3. Q-LEARNING
# ============================================================

def new_q_table():
    return {}


def get_q(q, state):
    return q.get(state, [0.0, 0.0, 0.0, 0.0])


def greedy_action(q, state, rng):
    values = get_q(q, state)
    best = max(values)

    choices = [
        a for a in range(4)
        if abs(values[a] - best) < 1e-12
    ]

    return rng.choice(choices)


def deterministic_greedy_action(q, state):
    """
    Evaluation uses deterministic tie-breaking.
    The first action with the highest Q-value is selected.
    """

    values = get_q(q, state)
    best = max(values)

    for action in range(4):
        if abs(values[action] - best) < 1e-12:
            return action

    return 0


def choose_action(q, state, rng):
    if rng.random() < EPSILON:
        return rng.randrange(4)

    return greedy_action(q, state, rng)


def train_q_learning(q, walls, episodes, rng):

    for _ in range(episodes):

        state = START

        for _ in range(MAX_STEPS):

            action = choose_action(q, state, rng)

            next_state, reward, done = get_next_state(
                state, action, walls
            )

            if state not in q:
                q[state] = [0.0] * 4

            current_value = q[state][action]

            if done:
                target = reward
            else:
                target = (
                    reward
                    + GAMMA * max(get_q(q, next_state))
                )

            q[state][action] = (
                current_value
                + ALPHA * (target - current_value)
            )

            state = next_state

            if done:
                break

    return q


# ============================================================
# 4. DETERMINISTIC POLICY EVALUATION
# ============================================================

def evaluate_policy(q, walls, episodes, seed=None):

    successes = 0
    successful_steps = []

    for _ in range(episodes):

        state = START

        for step in range(1, MAX_STEPS + 1):

            action = deterministic_greedy_action(
                q, state
            )

            next_state, _, done = get_next_state(
                state, action, walls
            )

            state = next_state

            if done:
                successes += 1
                successful_steps.append(step)
                break

    success_rate = 100.0 * successes / episodes

    if successful_steps:
        average_steps = (
            sum(successful_steps) / len(successful_steps)
        )
    else:
        average_steps = None

    return {
        "success": success_rate,
        "steps": average_steps
    }

def get_q_values(q_table, state):
    if state not in q_table:
        q_table[state] = [0.0, 0.0, 0.0, 0.0]

    return q_table[state]


def route_action(state, next_state):
    row_change = next_state[0] - state[0]
    col_change = next_state[1] - state[1]

    if row_change == -1:
        return 0  # UP
    elif row_change == 1:
        return 1  # DOWN
    elif col_change == -1:
        return 2  # LEFT
    elif col_change == 1:
        return 3  # RIGHT

    raise ValueError("Invalid route transition")
# ============================================================
# 5. BFS-GUIDED Q-TABLE REPAIR
# ============================================================

def bfs_guided_repair(q_table, walls):

    # Use the existing BFS route-finding function
    route = shortest_route(walls)

    if route is None:
        raise ValueError("No valid route exists in this maze.")

    route_values = [0.0] * len(route)

    # Direct reward for entering the goal
    route_values[-2] = GOAL_REWARD

    # Propagate discounted returns backwards
    for index in range(len(route) - 3, -1, -1):
        route_values[index] = (
            MOVE_REWARD + GAMMA * route_values[index + 1]
        )

    # Update Q-values along the shortest route
    for index in range(len(route) - 1):

        state = route[index]
        next_state = route[index + 1]

        action = route_action(state, next_state)

        values = get_q_values(q_table, state)

        values[:] = [-100.0] * 4
        values[action] = route_values[index]

    return q_table
# ============================================================
# 6. PRETRAINING AND VALIDATION
# ============================================================

def pretrain_base_maze(maze, rng, eval_seed):

    q = new_q_table()

    train_q_learning(
        q,
        maze["walls"],
        PRETRAIN_EPISODES,
        rng
    )

    total_episodes = PRETRAIN_EPISODES

    validation = evaluate_policy(
        q,
        maze["walls"],
        50,
        eval_seed
    )

    while (
        validation["success"] < 90.0
        and total_episodes < MAX_PRETRAIN_EPISODES
    ):

        train_q_learning(
            q,
            maze["walls"],
            500,
            rng
        )

        total_episodes += 500

        validation = evaluate_policy(
            q,
            maze["walls"],
            50,
            eval_seed
        )

    if validation["success"] < 90.0:
        raise RuntimeError(
            "Base maze pretraining failed to reach 90%."
        )

    return q, total_episodes, validation["success"]


# ============================================================
# 7. STATISTICS
# ============================================================

def mean_sd(values):

    values = [
        x for x in values
        if x is not None
    ]

    if not values:
        return None, None

    mean = sum(values) / len(values)

    variance = sum(
        (x - mean) ** 2 for x in values
    ) / len(values)

    return mean, math.sqrt(variance)


def format_stat(values, suffix=""):

    mean, sd = mean_sd(values)

    if mean is None:
        return "N/A"

    return f"{mean:.2f} +/- {sd:.2f}{suffix}"


# ============================================================
# 8. ONE STRATEGY THROUGH ONE ENVIRONMENT SEQUENCE
# ============================================================

def run_strategy(
    strategy,
    family,
    initial_q,
    training_seed,
    evaluation_seed
):

    q = copy.deepcopy(initial_q)

    rng = random.Random(training_seed)

    records = []

    for phase_index, label in enumerate(PHASE_SEQUENCE):

        maze = family[label]
        walls = maze["walls"]

        # All strategies use the same phase evaluation seed.
        eval_seed = evaluation_seed + phase_index * 100

        baseline = evaluate_policy(
            q,
            walls,
            EVAL_EPISODES,
            eval_seed
        )

        # Phase 1 is the original pretrained environment.
        if phase_index == 0:

            post = evaluate_policy(
                q,
                walls,
                EVAL_EPISODES,
                eval_seed
            )

            recovery = None

        else:

            if strategy == "RESET":
                q = new_q_table()

            elif strategy == "BFS_GUIDED_REPAIR":
                q = bfs_guided_repair(q, walls)

            # RETAIN and Q_LEARNING_ONLY preserve Q-values.

            post = evaluate_policy(
                q,
                walls,
                EVAL_EPISODES,
                eval_seed
            )

            recovery = None

            if strategy == "RETAIN":
                recovery = None

            elif strategy == "BFS_GUIDED_REPAIR":

                if post["success"] >= RECOVERY_THRESHOLD:
                    recovery = 0

            else:

                if post["success"] >= RECOVERY_THRESHOLD:
                    recovery = 0

                else:

                    for episode in range(
                        CHECKPOINT_INTERVAL,
                        MAX_ADAPT_EPISODES + 1,
                        CHECKPOINT_INTERVAL
                    ):

                        train_q_learning(
                            q,
                            walls,
                            CHECKPOINT_INTERVAL,
                            rng
                        )

                        checkpoint = evaluate_policy(
                            q,
                            walls,
                            EVAL_EPISODES,
                            eval_seed
                        )

                        if (
                            checkpoint["success"]
                            >= RECOVERY_THRESHOLD
                        ):
                            recovery = episode
                            break

        final = evaluate_policy(
            q,
            walls,
            EVAL_EPISODES,
            eval_seed
        )

        records.append({
            "phase": phase_index + 1,
            "environment": label,
            "baseline": baseline["success"],
            "post": post["success"],
            "recovery": recovery,
            "final": final["success"],
            "steps": final["steps"]
        })

    return records


# ============================================================
# 9. EXPERIMENT EXECUTION
# ============================================================

def run_experiment():

    print("=" * 65)
    print("EXPERIMENT 042")
    print("CORRECTED FINAL ROBUSTNESS AND GENERALISATION TEST")
    print("=" * 65)

    families, unique_layout_count = (
        generate_sequence_families(MASTER_SEED)
    )

    print("\nGENERATED ENVIRONMENT SEQUENCES")
    print("-" * 65)

    for i, family in enumerate(families):

        print(f"\nSEQUENCE {i + 1}")

        for phase_index, label in enumerate(PHASE_SEQUENCE):

            maze = family[label]

            print(
                f"Phase {phase_index + 1}: "
                f"Environment={label}, "
                f"Route={maze['route_length']} moves, "
                f"Obstacles={maze['obstacles']}, "
                f"Shortest routes={maze['route_count']}"
            )

    print("\nGlobally unique maze layouts:", unique_layout_count)

    print("\n" + "=" * 65)
    print("STARTING TRAINING AND EVALUATION")
    print("=" * 65)

    print(
        "Independent run-sequence evaluations:",
        NUM_SEQUENCES * RUNS_PER_SEQUENCE
    )

    results = {
        strategy: {
            phase: []
            for phase in range(1, len(PHASE_SEQUENCE) + 1)
        }
        for strategy in STRATEGIES
    }

    cumulative_recovery = {
        strategy: []
        for strategy in STRATEGIES
    }

    pretraining_episodes = []
    pretraining_success = []

    for sequence_index, family in enumerate(families):

        print(
            f"\nPROCESSING SEQUENCE "
            f"{sequence_index + 1}/{NUM_SEQUENCES}"
        )

        for run_index in range(RUNS_PER_SEQUENCE):

            run_seed = (
                MASTER_SEED
                + sequence_index * 100000
                + run_index * 1000
            )

            pretrain_rng = random.Random(run_seed)

            initial_q, pretrain_count, pretrain_rate = (
                pretrain_base_maze(
                    family["A"],
                    pretrain_rng,
                    run_seed + 500
                )
            )

            pretraining_episodes.append(pretrain_count)
            pretraining_success.append(pretrain_rate)

            # Common evaluation seed across all strategies.
            common_evaluation_seed = run_seed + 50000

            for strategy_index, strategy in enumerate(STRATEGIES):

                strategy_training_seed = (
                    run_seed + 20000 + strategy_index * 1000
                )

                records = run_strategy(
                    strategy,
                    family,
                    initial_q,
                    strategy_training_seed,
                    common_evaluation_seed
                )

                for record in records:

                    results[strategy][record["phase"]].append(
                        record
                    )

                # Phase 1 is deliberately excluded.
                # Only phases 2–6 measure adaptation recovery.
                if strategy != "RETAIN":

                    adaptation_recoveries = [
                        record["recovery"]
                        for record in records[1:]
                    ]

                    if all(
                        value is not None
                        for value in adaptation_recoveries
                    ):

                        cumulative_recovery[strategy].append(
                            sum(adaptation_recoveries)
                        )

    # ========================================================
    # 10. FINAL RESULTS
    # ========================================================

    print("\n")
    print("=" * 65)
    print("PRETRAINING VALIDATION")
    print("=" * 65)

    print(
        "Pretraining episodes:",
        format_stat(pretraining_episodes)
    )

    print(
        "Base-maze validation success:",
        format_stat(pretraining_success, "%")
    )

    for strategy in STRATEGIES:

        print("\n" + "-" * 65)
        print(strategy)
        print("-" * 65)

        for phase in range(1, len(PHASE_SEQUENCE) + 1):

            records = results[strategy][phase]

            print(f"\nPHASE {phase}")

            print(
                "Environment:",
                records[0]["environment"]
            )

            print(
                "Baseline success (%):",
                format_stat(
                    [r["baseline"] for r in records]
                )
            )

            print(
                "Post-intervention success (%):",
                format_stat(
                    [r["post"] for r in records]
                )
            )

            if phase == 1:

                recovery_text = (
                    "N/A — original pretrained environment"
                )

            elif strategy == "RETAIN":

                recovery_text = "N/A — no adaptation"

            else:

                recovery_values = [
                    r["recovery"] for r in records
                ]

                recovered = [
                    x for x in recovery_values
                    if x is not None
                ]

                unrecovered = len(records) - len(recovered)

                recovery_text = (
                    format_stat(recovered)
                    + f" | Unrecovered: {unrecovered}"
                )

            print("Recovery episodes:", recovery_text)

            print(
                "Final success (%):",
                format_stat(
                    [r["final"] for r in records]
                )
            )

            print(
                "Successful-trip steps:",
                format_stat(
                    [r["steps"] for r in records]
                )
            )

        if strategy == "RETAIN":

            print("\nCumulative adaptation recovery: N/A")

        else:

            print(
                "\nCumulative adaptation recovery episodes:",
                format_stat(
                    cumulative_recovery[strategy]
                ),
                f"| Complete sequences: "
                f"{len(cumulative_recovery[strategy])}"
            )

    print("\n")
    print("=" * 65)
    print("EXPERIMENT 042 COMPLETE")
    print("=" * 65)


# ============================================================
# RUN EXPERIMENT
# ============================================================

if __name__ == "__main__":
    run_experiment()
