import random
import statistics
from collections import deque

# ============================================================
# EXPERIMENT 041 — CORRECTED
# REPEATED ENVIRONMENTAL CHANGES AND LONG-TERM ADAPTATION
# ============================================================

GRID_SIZE = 7
START = (3, 0)
GOAL = (3, 6)

ACTIONS = {
    "UP": (-1, 0),
    "DOWN": (1, 0),
    "LEFT": (0, -1),
    "RIGHT": (0, 1)
}

ACTION_ORDER = list(ACTIONS.keys())

ALPHA = 0.1
GAMMA = 0.9
EPSILON = 0.2

PRETRAIN_EPISODES = 1200
ADAPT_EPISODES = 200
CHECKPOINT_INTERVAL = 10
RECOVERY_THRESHOLD = 90

EVAL_TRIALS = 30
FINAL_TRIALS = 100

RUNS_PER_SEQUENCE = 20
NUMBER_OF_SEQUENCES = 5

MAX_STEPS = GRID_SIZE * GRID_SIZE * 4

REWARD_GOAL = 20
REWARD_MOVE = -1
REWARD_COLLISION = -3

SEED = 41041

STRATEGIES = [
    "RETAIN",
    "RESET",
    "Q_LEARNING_ONLY",
    "BFS_GUIDED_REPAIR"
]


# ============================================================
# MAZE GENERATION
# ============================================================

def shortest_route(walls):

    queue = deque([(START, [START])])
    visited = {START}

    while queue:

        state, route = queue.popleft()

        if state == GOAL:
            return route

        for dr, dc in ACTIONS.values():

            next_state = (
                state[0] + dr,
                state[1] + dc
            )

            if (
                0 <= next_state[0] < GRID_SIZE
                and 0 <= next_state[1] < GRID_SIZE
                and next_state not in walls
                and next_state not in visited
            ):

                visited.add(next_state)
                queue.append(
                    (next_state, route + [next_state])
                )

    return None


def generate_maze(rng, used_layouts):

    possible_walls = [
        (r, c)
        for r in range(1, GRID_SIZE - 1)
        for c in range(1, GRID_SIZE - 1)
    ]

    while True:

        walls = frozenset(
            rng.sample(possible_walls, 8)
        )

        if walls in used_layouts:
            continue

        route = shortest_route(walls)

        if route is None:
            continue

        route_length = len(route) - 1

        if 8 <= route_length <= 18:

            used_layouts.add(walls)

            return {
                "walls": walls,
                "route": route,
                "route_length": route_length
            }


def generate_sequences():

    rng = random.Random(SEED)

    sequences = []
    used_layouts = set()

    for _ in range(NUMBER_OF_SEQUENCES):

        base = generate_maze(rng, used_layouts)

        changed_a = generate_maze(rng, used_layouts)
        changed_b = generate_maze(rng, used_layouts)
        changed_c = generate_maze(rng, used_layouts)

        # The fifth phase deliberately returns to the
        # original environment.
        sequences.append([
            base,
            changed_a,
            changed_b,
            changed_c,
            base
        ])

    return sequences


# ============================================================
# Q-TABLE
# ============================================================

def create_q_table():

    q = {}

    for r in range(GRID_SIZE):
        for c in range(GRID_SIZE):

            state = (r, c)

            q[state] = {
                action: 0.0
                for action in ACTIONS
            }

    return q


def copy_q_table(q):

    return {
        state: values.copy()
        for state, values in q.items()
    }


def choose_action(q, state, rng, training=True):

    if training and rng.random() < EPSILON:
        return rng.choice(ACTION_ORDER)

    values = q[state]
    best_value = max(values.values())

    # Deterministic tie-breaking during evaluation.
    # Random tie-breaking during training.
    best_actions = [
        action
        for action in ACTION_ORDER
        if values[action] == best_value
    ]

    if training:
        return rng.choice(best_actions)

    return best_actions[0]


# ============================================================
# ENVIRONMENT
# ============================================================

def take_step(state, action, walls):

    dr, dc = ACTIONS[action]

    next_state = (
        state[0] + dr,
        state[1] + dc
    )

    if (
        next_state[0] < 0
        or next_state[0] >= GRID_SIZE
        or next_state[1] < 0
        or next_state[1] >= GRID_SIZE
        or next_state in walls
    ):

        return state, REWARD_COLLISION, False

    if next_state == GOAL:
        return next_state, REWARD_GOAL, True

    return next_state, REWARD_MOVE, False


# ============================================================
# Q-LEARNING
# ============================================================

def train_episode(q, walls, rng):

    state = START

    for _ in range(MAX_STEPS):

        action = choose_action(
            q, state, rng, training=True
        )

        next_state, reward, done = take_step(
            state, action, walls
        )

        old_value = q[state][action]

        if done:
            target = reward

        else:
            target = (
                reward
                + GAMMA * max(q[next_state].values())
            )

        q[state][action] = (
            old_value
            + ALPHA * (target - old_value)
        )

        state = next_state

        if done:
            break


def train_agent(q, walls, episodes, rng):

    for _ in range(episodes):
        train_episode(q, walls, rng)


# ============================================================
# DETERMINISTIC EVALUATION
# ============================================================

def evaluate(q, walls, trials):

    successes = 0
    total_steps = 0

    for _ in range(trials):

        state = START

        for step in range(1, MAX_STEPS + 1):

            action = choose_action(
                q,
                state,
                rng=None,
                training=False
            )

            next_state, reward, done = take_step(
                state, action, walls
            )

            state = next_state

            if done:

                successes += 1
                total_steps += step
                break

    success_rate = successes / trials * 100

    if successes > 0:
        average_steps = total_steps / successes
    else:
        average_steps = None

    return success_rate, average_steps


# ============================================================
# BFS-GUIDED Q-TABLE REPAIR
# ============================================================

def bfs_guided_repair(q, walls):

    route = shortest_route(walls)

    if route is None:
        raise ValueError("Maze has no valid route.")

    # Start with the terminal reward.
    future_return = REWARD_GOAL

    # Work backwards from the state immediately before GOAL.
    for i in range(len(route) - 2, -1, -1):

        state = route[i]
        next_state = route[i + 1]

        chosen_action = None

        for action, (dr, dc) in ACTIONS.items():

            candidate = (
                state[0] + dr,
                state[1] + dc
            )

            if candidate == next_state:
                chosen_action = action
                break

        if chosen_action is None:
            raise ValueError(
                "Could not identify route action."
            )

        if next_state == GOAL:

            route_value = REWARD_GOAL

        else:

            route_value = (
                REWARD_MOVE
                + GAMMA * future_return
            )

        q[state][chosen_action] = route_value

        # Strongly discourage other actions at route states.
        for action in ACTIONS:

            if action != chosen_action:
                q[state][action] = route_value - 100.0

        future_return = route_value


# ============================================================
# RECOVERY MEASUREMENT
# ============================================================

def run_adaptation(q, walls, rng):

    # Check whether the policy already meets the threshold.
    immediate_success, _ = evaluate(
        q, walls, EVAL_TRIALS
    )

    if immediate_success >= RECOVERY_THRESHOLD:
        return 0

    # Train in checkpoints and stop at the first successful one.
    for episode in range(
        CHECKPOINT_INTERVAL,
        ADAPT_EPISODES + 1,
        CHECKPOINT_INTERVAL
    ):

        for _ in range(CHECKPOINT_INTERVAL):
            train_episode(q, walls, rng)

        success, _ = evaluate(
            q, walls, EVAL_TRIALS
        )

        if success >= RECOVERY_THRESHOLD:
            return episode

    # The threshold was not reached within the training budget.
    return None


# ============================================================
# STATISTICS
# ============================================================

def report(values):

    if not values:
        return "N/A"

    mean = statistics.mean(values)

    if len(values) > 1:
        sd = statistics.pstdev(values)
    else:
        sd = 0.0

    return f"{mean:.2f} +/- {sd:.2f}"


# ============================================================
# EXPERIMENT EXECUTION
# ============================================================

def run_experiment():

    print("=" * 70)
    print("EXPERIMENT 041 — CORRECTED")
    print("REPEATED ENVIRONMENTAL CHANGES AND LONG-TERM ADAPTATION")
    print("=" * 70)

    sequences = generate_sequences()

    print("\nGENERATED ENVIRONMENT SEQUENCES")

    for i, sequence in enumerate(sequences, 1):

        print(f"\nSEQUENCE {i}")

        for phase, maze in enumerate(sequence, 1):

            print(
                f"Phase {phase}: "
                f"Route={maze['route_length']} moves, "
                f"Obstacles={len(maze['walls'])}"
            )

    # --------------------------------------------------------
    # Result storage
    # --------------------------------------------------------

    results = {
        strategy: {
            phase: {
                "baseline": [],
                "post": [],
                "recovery": [],
                "unrecovered": 0,
                "final": [],
                "steps": []
            }
            for phase in range(1, 6)
        }
        for strategy in STRATEGIES
    }

    # Cumulative recovery cost for each independent
    # run-sequence evaluation.
    cumulative_costs = {
        strategy: []
        for strategy in STRATEGIES
    }

    total_runs = (
        NUMBER_OF_SEQUENCES * RUNS_PER_SEQUENCE
    )

    print("\n" + "=" * 70)
    print("STARTING TRAINING AND EVALUATION")
    print(
        f"Independent run-sequence evaluations: {total_runs}"
    )
    print("=" * 70)

    # --------------------------------------------------------
    # Main experiment loop
    # --------------------------------------------------------

    for sequence_index, sequence in enumerate(sequences):

        print(
            f"\nPROCESSING SEQUENCE "
            f"{sequence_index + 1}/{NUMBER_OF_SEQUENCES}"
        )

        for run_number in range(RUNS_PER_SEQUENCE):

            # Separate random stream for pretraining.
            pretrain_rng = random.Random(
                SEED
                + sequence_index * 100000
                + run_number * 1000
            )

            original_maze = sequence[0]
            original_q = create_q_table()

            train_agent(
                original_q,
                original_maze["walls"],
                PRETRAIN_EPISODES,
                pretrain_rng
            )

            # All strategies begin with identical knowledge.
            agents = {
                strategy: copy_q_table(original_q)
                for strategy in STRATEGIES
            }

            # Independent training random streams.
            strategy_rngs = {
                strategy: random.Random(
                    SEED
                    + sequence_index * 100000
                    + run_number * 1000
                    + (strategy_index + 1) * 100
                )
                for strategy_index, strategy
                in enumerate(STRATEGIES)
            }

            run_costs = {
                strategy: 0
                for strategy in STRATEGIES
            }

            # ------------------------------------------------
            # Five environmental phases
            # ------------------------------------------------

            for phase_index, maze in enumerate(sequence):

                phase_number = phase_index + 1
                walls = maze["walls"]

                for strategy in STRATEGIES:

                    q = agents[strategy]
                    rng = strategy_rngs[strategy]

                    # Measure performance before intervention.
                    baseline, _ = evaluate(
                        q, walls, EVAL_TRIALS
                    )

                    # ----------------------------------------
                    # Phase 1: baseline only
                    # ----------------------------------------

                    if phase_number == 1:

                        post = baseline
                        recovery = None

                    # ----------------------------------------
                    # Phases 2–5: apply strategy
                    # ----------------------------------------

                    else:

                        if strategy == "RESET":

                            q = create_q_table()
                            agents[strategy] = q

                        elif strategy == "BFS_GUIDED_REPAIR":

                            bfs_guided_repair(q, walls)

                        # RETAIN and Q_LEARNING_ONLY preserve
                        # their current Q-tables.

                        post, _ = evaluate(
                            q, walls, EVAL_TRIALS
                        )

                        # ------------------------------------
                        # Adaptation
                        # ------------------------------------

                        if strategy in (
                            "RESET",
                            "Q_LEARNING_ONLY"
                        ):

                            recovery = run_adaptation(
                                q, walls, rng
                            )

                            if recovery is None:

                                results[strategy][phase_number][
                                    "unrecovered"
                                ] += 1

                                # Count the full training budget
                                # in cumulative recovery cost.
                                run_costs[strategy] += (
                                    ADAPT_EPISODES
                                )

                            else:

                                results[strategy][phase_number][
                                    "recovery"
                                ].append(recovery)

                                run_costs[strategy] += recovery

                        else:

                            # RETAIN does not adapt.
                            if strategy == "BFS_GUIDED_REPAIR":

                                # Successful immediately after BFS repair.
                                recovery = 0
                                run_costs[strategy] += 0

                            else:
                                recovery = None
                            

                            if strategy == "BFS_GUIDED_REPAIR":
                                run_costs[strategy] += 0

                    # ----------------------------------------
                    # Final evaluation
                    # ----------------------------------------

                    final, steps = evaluate(
                        q, walls, FINAL_TRIALS
                    )

                    data = results[strategy][phase_number]

                    data["baseline"].append(baseline)
                    data["post"].append(post)
                    data["final"].append(final)

                    if steps is not None:
                        data["steps"].append(steps)

            # Store one cumulative total per run-sequence.
            for strategy in STRATEGIES:

                if strategy != "RETAIN":
                    cumulative_costs[strategy].append(
                        run_costs[strategy]
                    )

    # ========================================================
    # FINAL RESULTS
    # ========================================================

    print("\n\n" + "=" * 70)
    print("FINAL RESULTS")
    print("=" * 70)

    for strategy in STRATEGIES:

        print("\n" + "-" * 70)
        print(strategy)
        print("-" * 70)

        for phase in range(1, 6):

            data = results[strategy][phase]

            print(f"\nPHASE {phase}")

            print(
                "Baseline success (%):",
                report(data["baseline"])
            )

            print(
                "Post-intervention success (%):",
                report(data["post"])
            )

            print(
                "Recovery episodes (among recovered runs):",
                report(data["recovery"])
            )

            print(
                "Not recovered within budget:",
                data["unrecovered"]
            )

            print(
                "Final success (%):",
                report(data["final"])
            )

            print(
                "Successful-trip steps:",
                report(data["steps"])
            )

        if strategy == "RETAIN":

            print(
                "\nCumulative recovery episodes: N/A "
                "(no adaptation performed)"
            )

        else:

            print(
                "\nCumulative recovery cost per run-sequence:",
                report(cumulative_costs[strategy])
            )

            total_unrecovered = sum(
                results[strategy][phase]["unrecovered"]
                for phase in range(2, 6)
            )

            print(
                "Total phases not recovered within budget:",
                total_unrecovered
            )

    print("\n" + "=" * 70)
    print("EXPERIMENT 041 COMPLETE")
    print("=" * 70)

    print("\nMETHODOLOGY NOTES")
    print("- Phase 1 is a baseline-only control.")
    print("- Recovery threshold is checked immediately after intervention.")
    print("- Recovery training stops at the first successful checkpoint.")
    print("- Unrecovered phases are charged the full 200-episode budget.")
    print("- Evaluation uses deterministic action selection.")
    print("- Standard deviations are population standard deviations.")
    print("- BFS uses the complete maze layout.")


if __name__ == "__main__":
    run_experiment()