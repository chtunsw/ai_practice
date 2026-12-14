import math
import random

import pyspiel


class Node:
    def _init__(self, state: pyspiel.State, parent: Node | None):
        self.state = state
        self.parent: Node | None = parent
        self.children: list[Node] = []
        self.num_pick = 0
        self.num_value = 0


def make_ucb1(c: float = math.sqrt(2)):

    def ucb1(node: Node):
        best_children = []
        best_children_ucb1 = -math.inf
        for child in node.children:
            child_ucb1 = -child.num_value / child.num_pick + c * math.sqrt(
                math.log(node.num_pick) / child.num_pick
            )
            if child_ucb1 > best_children_ucb1:
                best_children_ucb1 = child_ucb1
                best_children = [child]
            elif child_ucb1 == best_children_ucb1:
                best_children.append(child)

        best_child = random.choice(best_children)
        return best_child

    return ucb1
