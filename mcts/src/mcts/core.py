import math
import random
from collections.abc import Callable

import pyspiel

"""
OpenSpiel (pyspiel) Cheat Sheet for Connect Four Game
-----------------------------------------------------
pyspiel.load_game(name)     -> Loads C++ game engine ("connect_four"); returns pyspiel.Game.
game.new_initial_state()    -> Creates empty 6x7 starting board; returns pyspiel.State.
state.current_player()      -> Returns next player ID: 0 (P1), 1 (P2), or -4 (terminal).
state.legal_actions()       -> Returns list[int] of open columns (e.g. [0..6], or [] if terminal).
state.is_terminal()         -> Returns bool indicating if game ended.
str(state)                  -> Returns ASCII board string ('.', 'x' (P1), 'o' (P2)) for printing.
state.apply_action(action)  -> Drops piece in column `action` IN-PLACE and flips turn; returns None.
state.clone()               -> Deep-copies C++ board state; returns new pyspiel.State.
state.child(action)         -> Clones state and applies `action` in one C++ call; returns new pyspiel.State.
state.player_return(player) -> Returns float outcome for `player` (0 or 1): 1.0 win, -1.0 loss, 0.0 draw/ongoing.
state.returns()             -> Returns list[float] for both players: [1.0, -1.0], [-1.0, 1.0], or [0.0, 0.0].
"""


"""
UCB1 Formula & OpenSpiel Reward Adaptation:

1. Classic UCB1 (assumes binary rewards in, where W_i = win count):
       UCB1 = (W_i / n_i) + C * sqrt( ln(N) / n_i )

2. OpenSpiel UCB1 (uses accumulated `state.returns()`, where V_i = total value):
       UCB1 = (V_i / n_i) + C * sqrt( ln(N) / n_i )

Where:
    - W_i : Total wins for child node i (binary: 1 = win, 0 = loss)
    - V_i : Total accumulated return from `state.returns()[player]` (e.g., [-1.0, 1.0])
    - n_i : Visit count of child node i
    - N   : Visit count of the parent node
    - C   : Exploration constant (typically sqrt(2) for, or scaled for [-1, 1])

Note:
    Substituting V_i for W_i generalizes UCB1 to zero-sum games (win=+1, draw=0,
    loss=-1) and non-binary score games without converting outcomes into win counts.
"""


class Node:
    def __init__(
        self,
        state: pyspiel.State,
        parent: Node | None = None,
        prev_action: int | None = None,
    ):
        """Initializes a tree node representing a single board state.

        Args:
            state: OpenSpiel board state at this node.
            parent: Parent Node that transitioned into this node (None for root).
            prev_action: Column index (0-6) played by parent to reach this node.
        """
        self.state = state
        self.parent = parent
        self.prev_action = prev_action  # Move that transitioned parent -> this node
        self.current_player = (
            state.current_player() if parent is None else 1 - parent.current_player
        )

        # Children to be populated later. Initialized as [].
        self.children: list[Node] = []
        self.expandable_moves: list[int] = state.legal_actions()
        self.visit_count: int = 0
        self.value_sum: float = 0.0


def make_ucb1(c: float = math.sqrt(2)) -> Callable[[Node], Node]:
    """Creates a UCB1 selection strategy function configured with exploration constant `c`.

    Args:
        c: Exploration constant balancing exploitation (Q-value) vs. exploration
          bonus. Defaults to sqrt(2).

    Returns:
        A selection strategy function `(node: Node) -> Node` that picks the child
        node with the highest UCB1 score.
    """

    def ucb1(node: Node) -> Node:
        """Selects the child node with the highest UCB1 score.

        Args:
            node: A fully expanded parent Node whose children are being compared.

        Returns:
            The child Node maximizing the UCB1 score.
        """
        best_children = []
        best_children_ucb1 = -math.inf
        for child in node.children:
            # since child nodes' player is the opponent of the current node's player,
            # child.value_sum measures how good the move is for child nodes' player,
            # so making it negative flips it into how good the move is for current node's player,
            # and you want to maximize the score for current node's player.
            child_ucb1 = -child.value_sum / child.visit_count + c * math.sqrt(
                math.log(node.visit_count) / child.visit_count
            )
            if child_ucb1 > best_children_ucb1:
                best_children_ucb1 = child_ucb1
                best_children = [child]
            elif child_ucb1 == best_children_ucb1:
                best_children.append(child)

        # break tie randomly
        best_child = random.choice(best_children)
        return best_child

    return ucb1


default_selection_strategy = make_ucb1()


class MCTS:
    def __init__(
        self,
        num_searches: int = 5000,
        selection_strategy: Callable[[Node], Node] = default_selection_strategy,
    ):
        """Initializes the Monte Carlo Tree Search controller.

        Args:
            num_searches: Number of simulated rollouts to run per move.
            selection_strategy: Strategy for selecting child nodes during tree search.
        """
        self.num_searches = num_searches
        self.selection_strategy = selection_strategy

    def is_fully_expanded(self, node: Node) -> bool:
        """Checks if all legal moves from `node` have been created as child nodes.

        Args:
            node: The tree Node to inspect.

        Returns:
            True if `node` has at least one child and no untried moves left.
        """
        return len(node.expandable_moves) == 0 and len(node.children) > 0

    def select(self, node: Node) -> Node:
        """Picks the best child node using the configured selection strategy.

        Args:
            node: A fully expanded parent Node whose children are being compared.

        Returns:
            The selected child Node.
        """
        next_node = node
        while self.is_fully_expanded(next_node):
            next_node = self.selection_strategy(next_node)
        return next_node

    def expand(self, node: Node) -> Node:
        """Creates one new child node from an untried legal move.

        Args:
            node: A non-terminal leaf Node with at least one untried move left.

        Returns:
            The newly created child Node.
        """
        if node.state.is_terminal():
            return node
        idx = random.randrange(len(node.expandable_moves))
        action = node.expandable_moves.pop(idx)
        child = Node(state=node.state.child(action), parent=node, prev_action=action)
        node.children.append(child)
        return child

    def simulate(self, node: Node) -> float:
        """Plays a random game from `node` to the end and returns its outcome.

        Args:
            node: The leaf Node to evaluate.

        Returns:
            Outcome (+1.0, 0.0, or -1.0) from `node.current_player`'s perspective.
        """
        if node.state.is_terminal():
            return node.state.player_return(node.current_player)

        rollout_state = node.state.clone()
        while not rollout_state.is_terminal():
            action = random.choice(rollout_state.legal_actions())
            rollout_state.apply_action(action)

        return rollout_state.player_return(node.current_player)

    def backpropagate(self, node: Node | None, simulate_res: float) -> None:
        """Propagates a rollout result up to the root, flipping signs each turn.

        Args:
            node: The leaf Node where the rollout started.
            simulate_res: Outcome (+1.0, 0.0, or -1.0) from `node.current_player`'s view.
        """
        current_node = node
        current_node.visit_count += 1
        current_node.value_sum += simulate_res
        while current_node.parent:
            current_node = current_node.parent
            current_node.visit_count += 1
            current_node.value_sum += (
                simulate_res
                if current_node.current_player == node.current_player
                else -simulate_res
            )

    def find_best_action(self, node: Node):
        """Selects the action leading to the most-visited child node (breaking ties randomly).

        Args:
            node: The root Node whose immediate children are being compared.

        Returns:
            Column index (0-6) of the most-visited child node.
        """
        max_visit = 0
        best_children = []
        for child in node.children:
            if child.visit_count > max_visit:
                max_visit = child.visit_count
                best_children = [child]
            elif child.visit_count == max_visit:
                best_children.append(child)
        best_child = random.choice(best_children)
        return best_child.prev_action

    def search(self, state: pyspiel.State) -> int:
        """Runs `num_searches` simulations and returns the most-visited column.

        Args:
            state: The current live OpenSpiel board state.

        Returns:
            Column index (0-6) of the most-visited child node.
        """
        root = Node(state)

        for _ in range(self.num_searches):
            # 1. Selection
            leaf = self.select(root)
            # 2. Expansion
            child = self.expand(leaf)
            # 3. Simulation
            simulate_res = self.simulate(child)
            # 4. Backpropagation
            self.backpropagate(child, simulate_res)

        best_action = self.find_best_action(root)
        return best_action


if __name__ == "__main__":
    game = pyspiel.load_game("connect_four")
    state = game.new_initial_state()
    mcts = MCTS()

    while not state.is_terminal():
        print("\n" + str(state))
        print("0 1 2 3 4 5 6")

        if state.current_player() == 0:
            legal = state.legal_actions()
            try:
                action = int(input("Your move (0-6): "))
            except ValueError:
                print("Please enter a number between 0 and 6.")
                continue

            if action not in legal:
                print("Invalid column!")
                continue
        else:
            print("AI is thinking...")
            action = mcts.search(state)

        state.apply_action(action)

    print("\n" + str(state))
    returns = state.returns()
    if returns[0] == 1.0:
        print("You win!")
    elif returns[1] == 1.0:
        print("AI wins!")
    else:
        print("It's a draw!")
