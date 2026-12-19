import math
import random
from collections.abc import Callable

import pyspiel


class Node:
    def __init__(
        self,
        state: pyspiel.State,
        parent: Node | None = None,
        prev_action: int | None = None,
    ):
        self.state = state
        self.parent = parent
        self.prev_action = prev_action
        self.children: list[Node] = []
        self.expandable_moves: list[int] = state.legal_actions()
        self.current_player = (
            state.current_player() if parent is None else 1 - parent.current_player
        )
        self.num_visit = 0
        self.num_value = 0


def make_ucb1(c: float = math.sqrt(2)):

    def ucb1(node: Node):
        best_children = []
        best_children_ucb1 = -math.inf
        for child in node.children:
            child_ucb1 = -child.num_value / child.num_visit + c * math.sqrt(
                math.log(node.num_visit) / child.num_visit
            )
            if child_ucb1 > best_children_ucb1:
                best_children_ucb1 = child_ucb1
                best_children = [child]
            elif child_ucb1 == best_children_ucb1:
                best_children.append(child)

        best_child = random.choice(best_children)
        return best_child

    return ucb1


default_select_strategy = make_ucb1()


class MCTS:
    def __init__(
        self,
        num_iterations: int = 5000,
        select_strategy: Callable[[Node], Node] = default_select_strategy,
    ):
        self.num_iterations = num_iterations
        self.select_strategy = select_strategy

    def is_fully_expanded(self, node: Node):
        return len(node.expandable_moves) == 0 and len(node.children) > 0

    def select(self, node: Node):
        next_node = node
        while self.is_fully_expanded(next_node):
            next_node = self.select_strategy(next_node)
        return next_node

    def expand(self, node: Node):
        if node.state.is_terminal():
            return node
        idx = random.randrange(len(node.expandable_moves))
        action = node.expandable_moves.pop(idx)
        child = Node(state=node.state.child(action), parent=node, prev_action=action)
        node.children.append(child)
        return child

    def simulate(self, node: Node):
        if node.state.is_terminal():
            return node.state.player_return(node.current_player)
        rollout_state = node.state.clone()
        while not rollout_state.is_terminal():
            action = random.choice(rollout_state.legal_actions())
            rollout_state.apply_action(action)
        return rollout_state.player_return(node.current_player)

    def backpropagate(self, node: Node, simulate_res: float):
        current_node = node
        current_node.num_visit += 1
        current_node.num_value += simulate_res
        while current_node.parent:
            current_node = current_node.parent
            current_node.num_visit += 1
            current_node.num_value += (
                simulate_res
                if current_node.current_player == node.current_player
                else -simulate_res
            )

    def find_best_action(self, node: Node):
        max_visit = 0
        best_children = []
        for child in node.children:
            if child.num_visit > max_visit:
                max_visit = child.num_visit
                best_children = [child]
            elif child.num_visit == max_visit:
                best_children.append(child)
        best_child = random.choice(best_children)
        return best_child.prev_action

    def search(self, state: pyspiel.State):
        root = Node(state)

        for i in range(self.num_iterations):
            leaf = self.select(root)
            child = self.expand(leaf)
            simulate_res = self.simulate(child)
            self.backpropagate(child, simulate_res)

        best_action = self.find_best_action(root)
        return best_action


if __name__ == "__main__":
    game = pyspiel.load_game("connect_four")
    state = game.new_initial_state()
    mcts = MCTS()

    while not state.is_terminal():
        print("\n" + str(state) + "\n")
        if state.current_player() == 0:
            legal = state.legal_actions()
            try:
                action = int(input("Input your move 0 - 6:"))
            except ValueError:
                print("Please enter a number between 0 and 6.")
                continue
            if action not in legal:
                print("need valid input")
                continue
        elif state.current_player() == 1:
            action = mcts.search(state)
        state.apply_action(action)

    print("\n" + str(state) + "\n")
    res = state.returns()
    if res[0] == 1:
        print("you win!")
    elif res[0] == -1:
        print("you lose!")
