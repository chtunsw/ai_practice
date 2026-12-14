import pyspiel

class Node:
    def _init__(self, state: pyspiel.State):
        self.state = state
        self.children = []
        self.num_pick = 0
        self.num_value = 0

def make_ucb1(c:float):

    def ucb1(node: Node):

