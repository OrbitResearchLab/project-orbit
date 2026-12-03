import random
import statistics
from collections import deque

# ================================================================
# PROJECT ORBIT — EXPERIMENT 40C
# STRICTLY CONTROLLED MAZE COMPLEXITY AND ADAPTATION
# ================================================================

ALPHA = 0.10
GAMMA = 0.90
EPSILON = 0.20

GOAL_REWARD = 20.0
STEP_REWARD = -1.0
COLLISION_REWARD = -3.0

RUNS = 20
TARGET_MAZES = 5

PRETRAIN_CHUNK = 1000
MAX_PRETRAIN_EPISODES = 10000

ADAPT_EPISODES = 300
CHECKPOINT_INTERVAL = 10
CHECKPOINT_TRIALS = 30
FINAL_TRIALS = 100
BASELINE_TRIALS = 30

ACTIONS = [
    (-1, 0),  # UP
    (1, 0),   # DOWN
    (0, -1),  # LEFT
    (0, 1)    # RIGHT
]

ACTION_NAMES = ["UP", "DOWN", "LEFT", "RIGHT"]

CONFIGS = [
    {
        "name": "EASY",
        "size": 5,
        "min_route": 10,
        "max_route": 12
    },
    {
        "name": "MODERATE",
        "size": 7,
        "min_route": 14,
        "max_route": 16
    },
    {
        "name": "HARD",
        "size": 9,
        "min_route": 20,
        "max_route": 22
    },
    {
        "name": "VERY HARD",
        "size": 11,
        "min_route": 26,
        "max_route": 28
    }
]

STRATEGIES = [
    "RETAIN",
    "RESET",
    "Q_LEARNING_ONLY",
    "BFS_GUIDED_REPAIR"
]


# ================================================================
# 1. BASIC ENVIRONMENT FUNCTIONS
# ================================================================

def create_q_table():
    return {}


def get_q_values(q_table, state):

    if state not in q_table:
        q_table[state] = [0.0, 0.0, 0.0, 0.0]

    return q_table[state]


def create_base_points(size):

    start = (size // 2, 0)
    goal = (size // 2, size - 1)

    return start, goal


def is_valid(position, size, walls):

    r, c = position

    return (
        0 <= r < size
        and 0 <= c < size
        and position not in walls
    )


def move(state, action, size, walls):

    dr, dc = ACTIONS[action]

    next_state = (
        state[0] + dr,
        state[1] + dc
    )

    if not is_valid(next_state, size, walls):

        return state, COLLISION_REWARD

    return next_state, STEP_REWARD


# ================================================================
# 2. BREADTH-FIRST SEARCH
# ================================================================

def bfs(start, goal, size, walls):

    queue = deque([start])

    distances = {start: 0}
    parents = {start: None}
    path_counts = {start: 1}

    while queue:

        current = queue.popleft()

        for action, (dr, dc) in enumerate(ACTIONS):

            nxt = (
                current[0] + dr,
                current[1] + dc
            )

            if not is_valid(nxt, size, walls):
                continue

            new_distance = distances[current] + 1

            if nxt not in distances:

                distances[nxt] = new_distance
                parents[nxt] = current
                path_counts[nxt] = path_counts[current]

                queue.append(nxt)

            elif distances[nxt] == new_distance:

                path_counts[nxt] += path_counts[current]

    if goal not in distances:

        return None, 0

    route = []
    current = goal

    while current is not None:

        route.append(current)
        current = parents[current]

    route.reverse()

    return route, path_counts[goal]


def route_action(first, second):

    difference = (
        second[0] - first[0],
        second[1] - first[1]
    )

    return ACTIONS.index(difference)


# ================================================================
# 3. STRICT MAZE VALIDATION
# ================================================================

def validate_maze(
    maze,
    config,
    base_route=None
):

    size = maze["size"]

    route, route_count = bfs(
        maze["start"],
        maze["goal"],
        size,
        maze["walls"]
    )

    if route is None:
        return False

    route_length = len(route) - 1

    # Strict route-length requirement.
    if not (
        config["min_route"]
        <= route_length
        <= config["max_route"]
    ):
        return False

    # Limit shortest-route alternatives.
    if route_count < 1 or route_count > 20:
        return False

    # For changed mazes, the original route must be blocked.
    if base_route is not None:

        if not any(
            cell in maze["walls"]
            for cell in base_route[1:-1]
        ):
            return False

    maze["route"] = route
    maze["route_length"] = route_length
    maze["shortest_route_count"] = route_count

    return True


# ================================================================
# 4. BASE MAZE GENERATION
# ================================================================

def generate_base_maze(config, rng):

    size = config["size"]

    start, goal = create_base_points(size)

    for attempt in range(200000):

        walls = set()

        for r in range(size):
            for c in range(size):

                cell = (r, c)

                if cell in (start, goal):
                    continue

                if rng.random() < 0.24:
                    walls.add(cell)

        maze = {
            "size": size,
            "start": start,
            "goal": goal,
            "walls": walls
        }

        if validate_maze(maze, config):

            # Require a unique shortest route for the base maze.
            if maze["shortest_route_count"] == 1:

                return maze

    raise RuntimeError(
        "Could not generate a valid base maze for "
        + config["name"]
    )


# ================================================================
# 5. CHANGED MAZE GENERATION
# ================================================================

def generate_changed_mazes(base_maze, config, rng):

    size = base_maze["size"]

    base_walls = set(base_maze["walls"])
    base_route = list(base_maze["route"])

    start = base_maze["start"]
    goal = base_maze["goal"]

    route_cells = base_route[1:-1]

    removable_walls = list(base_walls)

    addable_cells = [
        (r, c)
        for r in range(size)
        for c in range(size)
        if (r, c) not in base_walls
        and (r, c) not in base_route
        and (r, c) not in (start, goal)
    ]

    if not route_cells or not removable_walls or not addable_cells:

        raise RuntimeError(
            "Insufficient cells to construct changed mazes."
        )

    generated = []
    seen = set()

    attempts = 0
    maximum_attempts = 500000

    while len(generated) < TARGET_MAZES:

        attempts += 1

        if attempts > maximum_attempts:

            raise RuntimeError(
                "Could not generate five strictly valid changed "
                "mazes for " + config["name"]
                + ". No route constraints were relaxed."
            )

        walls = set(base_walls)

        # Block an interior cell on the original route.
        blocked_cell = rng.choice(route_cells)
        walls.add(blocked_cell)

        # Change the obstacle layout through wall swaps.
        maximum_swaps = min(
            3,
            len(removable_walls),
            len(addable_cells)
        )

        swap_count = rng.randint(1, maximum_swaps)

        removed = rng.sample(
            removable_walls,
            swap_count
        )

        added = rng.sample(
            addable_cells,
            swap_count
        )

        for cell in removed:
            walls.remove(cell)

        for cell in added:
            walls.add(cell)

        # Guarantee that the original route remains blocked.
        walls.add(blocked_cell)

        maze = {
            "size": size,
            "start": start,
            "goal": goal,
            "walls": walls,
            "blocked_original_route_cell": blocked_cell
        }

        if not validate_maze(
            maze,
            config,
            base_route
        ):
            continue

        signature = frozenset(walls)

        if signature in seen:
            continue

        seen.add(signature)
        generated.append(maze)

    return generated


# ================================================================
# 6. Q-LEARNING
# ================================================================

def choose_action(q_table, state, rng, explore=True):

    values = get_q_values(q_table, state)

    if explore and rng.random() < EPSILON:

        return rng.randrange(4)

    maximum = max(values)

    best_actions = [
        action
        for action, value in enumerate(values)
        if abs(value - maximum) < 1e-10
    ]

    if explore:
        return rng.choice(best_actions)

    return best_actions[0]


def train_episode(q_table, maze, rng):

    size = maze["size"]
    walls = maze["walls"]

    start = maze["start"]
    goal = maze["goal"]

    state = start

    maximum_steps = 4 * size * size

    for _ in range(maximum_steps):

        action = choose_action(
            q_table,
            state,
            rng,
            explore=True
        )

        next_state, reward = move(
            state,
            action,
            size,
            walls
        )

        done = next_state == goal

        if done:
            reward = GOAL_REWARD

        current_values = get_q_values(
            q_table,
            state
        )

        if done:

            target = reward

        else:

            next_values = get_q_values(
                q_table,
                next_state
            )

            target = reward + GAMMA * max(next_values)

        current_values[action] += ALPHA * (
            target - current_values[action]
        )

        state = next_state

        if done:
            break


# ================================================================
# 7. POLICY EVALUATION
# ================================================================

def evaluate_policy(q_table, maze, trials, rng):

    size = maze["size"]
    walls = maze["walls"]

    start = maze["start"]
    goal = maze["goal"]

    successes = 0
    successful_steps = []

    for _ in range(trials):

        state = start
        visited = set()

        maximum_steps = 4 * size * size

        for step in range(1, maximum_steps + 1):

            if state == goal:

                successes += 1
                successful_steps.append(step - 1)
                break

            if state in visited:
                break

            visited.add(state)

            action = choose_action(
                q_table,
                state,
                rng,
                explore=False
            )

            next_state, reward = move(
                state,
                action,
                size,
                walls
            )

            state = next_state

            if state == goal:

                successes += 1
                successful_steps.append(step)
                break

    success_rate = 100 * successes / trials

    average_steps = (
        statistics.mean(successful_steps)
        if successful_steps
        else None
    )

    return success_rate, average_steps


# ================================================================
# 8. PRETRAINING AND VALIDATION
# ================================================================

def pretrain_agent(base_maze, rng):

    q_table = create_q_table()

    episodes = 0

    while episodes < MAX_PRETRAIN_EPISODES:

        for _ in range(PRETRAIN_CHUNK):

            train_episode(
                q_table,
                base_maze,
                rng
            )

        episodes += PRETRAIN_CHUNK

        success, average_steps = evaluate_policy(
            q_table,
            base_maze,
            30,
            rng
        )

        # Require both high success and shortest-path performance.
        if (
            success >= 90
            and average_steps is not None
            and abs(
                average_steps - base_maze["route_length"]
            ) < 0.01
        ):

            return q_table, episodes

    raise RuntimeError(
        "Pretraining failed to achieve the required performance."
    )


# ================================================================
# 9. BFS-GUIDED Q-TABLE REPAIR
# ================================================================



def bfs_guided_repair(q_table, maze):

    route = maze["route"]

    for index in range(len(route) - 2, -1, -1):

        state = route[index]
        next_state = route[index + 1]

        action = route_action(state, next_state)

        # Reaching the goal gives the terminal reward directly.
        if next_state == maze["goal"]:
            route_return = GOAL_REWARD

        else:
            next_values = get_q_values(
                q_table,
                next_state
            )

            route_return = (
                STEP_REWARD
                + GAMMA * max(next_values)
            )

        values = get_q_values(q_table, state)

        # Make the route action uniquely preferable.
        values[:] = [route_return - 100.0] * 4
        values[action] = route_return

    return q_table

# ================================================================
# 10. ADAPTATION
# ================================================================

def adapt_q_learning(q_table, maze, rng):

    for episode in range(
        1,
        ADAPT_EPISODES + 1
    ):

        train_episode(
            q_table,
            maze,
            rng
        )

        if episode % CHECKPOINT_INTERVAL == 0:

            success, _ = evaluate_policy(
                q_table,
                maze,
                CHECKPOINT_TRIALS,
                rng
            )

            if success >= 90:

                return episode

    return None


# ================================================================
# 11. STRATEGY EXECUTION
# ================================================================

def run_strategy(
    strategy,
    pretrained_q,
    maze,
    rng
):

    q_table = {
        state: values.copy()
        for state, values in pretrained_q.items()
    }

    baseline_success, _ = evaluate_policy(
        pretrained_q,
        maze,
        BASELINE_TRIALS,
        rng
    )

    if strategy == "RETAIN":

        post_success, _ = evaluate_policy(
            q_table,
            maze,
            CHECKPOINT_TRIALS,
            rng
        )

        recovery = (
            0 if post_success >= 90 else None
        )

    elif strategy == "RESET":

        q_table = create_q_table()

        post_success, _ = evaluate_policy(
            q_table,
            maze,
            CHECKPOINT_TRIALS,
            rng
        )

        recovery = adapt_q_learning(
            q_table,
            maze,
            rng
        )

    elif strategy == "Q_LEARNING_ONLY":

        post_success, _ = evaluate_policy(
            q_table,
            maze,
            CHECKPOINT_TRIALS,
            rng
        )

        recovery = adapt_q_learning(
            q_table,
            maze,
            rng
        )

    elif strategy == "BFS_GUIDED_REPAIR":

        bfs_guided_repair(
            q_table,
            maze
        )

        post_success, _ = evaluate_policy(
            q_table,
            maze,
            CHECKPOINT_TRIALS,
            rng
        )

        recovery = (
            0 if post_success >= 90 else None
        )

    else:

        raise ValueError("Unknown strategy")

    final_success, final_steps = evaluate_policy(
        q_table,
        maze,
        FINAL_TRIALS,
        rng
    )

    return {
        "baseline": baseline_success,
        "post": post_success,
        "recovery": recovery,
        "final": final_success,
        "steps": final_steps
    }


# ================================================================
# 12. STATISTICS
# ================================================================

def mean_sd(values):

    valid = [
        value
        for value in values
        if value is not None
    ]

    if not valid:
        return "N/A"

    if len(valid) == 1:

        return (
            f"{valid[0]:.2f} +/- 0.00"
        )

    return (
        f"{statistics.mean(valid):.2f} +/- "
        f"{statistics.stdev(valid):.2f}"
    )


def print_summary(strategy, records):

    print("\n", strategy)

    print(
        "Baseline success (%):",
        mean_sd([r["baseline"] for r in records])
    )

    print(
        "Post-intervention success (%):",
        mean_sd([r["post"] for r in records])
    )

    print(
        "Recovery episodes:",
        mean_sd([r["recovery"] for r in records])
    )

    print(
        "Final success (%):",
        mean_sd([r["final"] for r in records])
    )

    print(
        "Successful-trip steps:",
        mean_sd([r["steps"] for r in records])
    )


# ================================================================
# 13. MAIN EXPERIMENT
# ================================================================

def main():

    master_rng = random.Random(40040)

    all_results = {}

    print("=" * 65)
    print("PROJECT ORBIT — EXPERIMENT 040C")
    print("STRICTLY CONTROLLED MAZE COMPLEXITY AND ADAPTATION")
    print("=" * 65)

    for config in CONFIGS:

        name = config["name"]
        size = config["size"]

        print("\n" + "=" * 65)
        print("DIFFICULTY:", name)
        print("GRID:", size, "x", size)

        print(
            "Required route:",
            config["min_route"],
            "to",
            config["max_route"],
            "moves"
        )

        print("=" * 65)

        # --------------------------------------------------------
        # Generate base maze.
        # --------------------------------------------------------

        base_maze = generate_base_maze(
            config,
            master_rng
        )

        print("\nBASE MAZE")
        print("Obstacles:", len(base_maze["walls"]))
        print("Shortest route:", base_maze["route_length"])
        print(
            "Shortest route count:",
            base_maze["shortest_route_count"]
        )

        # --------------------------------------------------------
        # Generate five strictly valid changed mazes.
        # --------------------------------------------------------

        changed_mazes = generate_changed_mazes(
            base_maze,
            config,
            master_rng
        )

        print("\nCHANGED MAZES")

        for index, maze in enumerate(
            changed_mazes,
            1
        ):

            print(
                "Maze", index,
                "| Obstacles:", len(maze["walls"]),
                "| Route:", maze["route_length"],
                "| Shortest routes:",
                maze["shortest_route_count"],
                "| Original route blocked:",
                maze["blocked_original_route_cell"]
            )

        # Final independent validation.
        for maze in changed_mazes:

            assert validate_maze(
                maze,
                config,
                base_maze["route"]
            )

        print(
            "\nGENERATION VALIDATION: PASSED"
        )

        # --------------------------------------------------------
        # Prepare result storage.
        # --------------------------------------------------------

        results = {
            strategy: []
            for strategy in STRATEGIES
        }

        pretraining_budgets = []

        # --------------------------------------------------------
        # Independent runs.
        # --------------------------------------------------------

        for run_number in range(1, RUNS + 1):

            run_rng = random.Random(
                master_rng.randrange(1, 10**12)
            )

            pretrained_q, pretrain_episodes = pretrain_agent(
                base_maze,
                run_rng
            )

            pretraining_budgets.append(
                pretrain_episodes
            )

            for maze in changed_mazes:

                for strategy in STRATEGIES:

                    strategy_rng = random.Random(
                        master_rng.randrange(1, 10**12)
                    )

                    record = run_strategy(
                        strategy,
                        pretrained_q,
                        maze,
                        strategy_rng
                    )

                    results[strategy].append(
                        record
                    )

            if run_number % 5 == 0:

                print(
                    "Completed independent run:",
                    run_number,
                    "/",
                    RUNS
                )

        # --------------------------------------------------------
        # Display results.
        # --------------------------------------------------------

        print("\nPRETRAINING")

        print(
            "Episodes to base-maze performance:",
            mean_sd(pretraining_budgets)
        )

        print("\nSTRATEGY RESULTS")

        for strategy in STRATEGIES:

            print_summary(
                strategy,
                results[strategy]
            )

        all_results[name] = results

    # ============================================================
    # EXPERIMENT COMPLETE
    # ============================================================

    print("\n" + "=" * 65)
    print("EXPERIMENT 040C COMPLETE")
    print("=" * 65)

    print(
        "Each difficulty contains",
        RUNS * TARGET_MAZES,
        "paired target-maze evaluations per strategy."
    )

    print(
        "All changed mazes passed strict route-length validation."
    )

    print(
        "Recovery checkpoints:",
        CHECKPOINT_INTERVAL,
        "episodes."
    )

    print(
        "Standard deviation: sample SD."
    )

    print(
        "\nBFS-guided repair uses the complete target maze layout."
    )

    print(
        "It is model-informed, not model-free Q-learning."
    )

    print("\nEND OF EXPERIMENT 040C")


if __name__ == "__main__":
    main()
