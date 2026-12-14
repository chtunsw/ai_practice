import math
import random
import pyspiel


"""
OpenSpiel (pyspiel) Cheat Sheet for Connect Four MCTS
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
    # Move that transitioned parent -> this node
    self.prev_action = prev_action
    self.current_player = (
        state.current_player() if parent is None else 1 - parent.current_player
    )

    self.children = []
    self.expandable_moves = state.legal_actions()
    self.visit_count = 0
    self.value_sum = 0


class MCTS:

  def __init__(self, num_searches: int = 5000, c: float = math.sqrt(2)):
    """Initializes the Monte Carlo Tree Search controller.

    Args:
        num_searches: Number of simulated rollouts to run per move.
        c: Exploration constant balancing exploitation vs. exploration in UCB1.
    """
    self.num_searches = num_searches
    self.c = c

  def is_fully_expanded(self, node: Node) -> bool:
    """Checks if all legal moves from `node` have been created as child nodes.

    Args:
        node: The tree Node to inspect.
    """
    return len(node.expandable_moves) == 0 and len(node.children) > 0

  def select(self, node: Node) -> Node:
    """Picks the child node with the highest ucb.

    Args:
        node: A fully expanded parent Node whose children are being compared.
    """
    best_child = None
    best_ucb = -float("inf")
    log_parent_visits = math.log(node.visit_count)

    for child in node.children:
      # Negate child's Q-value because child.current_player is the opponent
      q_value = -child.value_sum / child.visit_count
      u_value = self.c * math.sqrt(log_parent_visits / child.visit_count)
      ucb = q_value + u_value

      if ucb > best_ucb:
        best_ucb = ucb
        best_child = child
    return best_child

  def expand(self, node: Node) -> Node:
    """Creates one new child node from an untried legal move.

    Args:
        node: A non-terminal leaf Node with at least one untried move left.
    """
    idx = random.randrange(len(node.expandable_moves))
    action = node.expandable_moves.pop(idx)

    child = Node(node.state.child(action), parent=node, prev_action=action)
    node.children.append(child)
    return child

  def simulate(self, node: Node) -> float:
    """Plays a random game from `node` to the end and returns its outcome.

    Args:
        node: The new leaf Node to evaluate.
    """
    if node.state.is_terminal():
      return node.state.player_return(node.current_player)

    rollout_state = node.state.clone()
    while not rollout_state.is_terminal():
      action = random.choice(rollout_state.legal_actions())
      rollout_state.apply_action(action)

    return rollout_state.player_return(node.current_player)

  def backpropagate(self, node: Node | None, value: float) -> None:
    """Propagates a rollout result up to the root, flipping signs each turn.

    Args:
        node: The leaf Node where the rollout started.
        value: Outcome (+1.0, 0.0, or -1.0) from `node.current_player`'s view.
    """
    while node is not None:
      node.value_sum += value
      node.visit_count += 1
      value = -value
      node = node.parent

  def search(self, state: pyspiel.State) -> int:
    """Runs `num_searches` simulations and returns the most-visited column.

    Args:
        state: The current live OpenSpiel board state.
    """
    root = Node(state)

    for _ in range(self.num_searches):
      node = root

      # 1. Selection
      while self.is_fully_expanded(node):
        node = self.select(node)

      # 2. Expansion
      if not node.state.is_terminal():
        node = self.expand(node)

      # 3. Simulation
      value = self.simulate(node)

      # 4. Backpropagation
      self.backpropagate(node, value)

    best_child = max(root.children, key=lambda c: c.visit_count)
    return best_child.prev_action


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
