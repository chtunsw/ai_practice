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

  def __init__(self, state, parent=None, prev_action=None):
    self.state = state
    self.parent = parent
    self.prev_action = prev_action  # Move that transitioned parent -> this node
    self.current_player = (
        state.current_player() if parent is None else 1 - parent.current_player
    )

    self.children = []
    self.expandable_moves = state.legal_actions()
    self.visit_count = 0
    self.value_sum = 0

class MCTS:

  def __init__(self, num_searches=5000, c=1.41):
    self.num_searches = num_searches
    self.c = c

  def is_fully_expanded(self, node):
    return len(node.expandable_moves) == 0 and len(node.children) > 0

  def select(self, node):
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

  def expand(self, node):
    idx = random.randrange(len(node.expandable_moves))
    action = node.expandable_moves.pop(idx)

    child = Node(node.state.child(action), parent=node, prev_action=action)
    node.children.append(child)
    return child

  def simulate(self, node):
    if node.state.is_terminal():
      return node.state.player_return(node.current_player)

    rollout_state = node.state.clone()
    while not rollout_state.is_terminal():
      action = random.choice(rollout_state.legal_actions())
      rollout_state.apply_action(action)

    return rollout_state.player_return(node.current_player)

  def backpropagate(self, node, value):
    while node is not None:
      node.value_sum += value
      node.visit_count += 1
      value = -value
      node = node.parent

  def search(self, state):
    root = Node(state.clone())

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
  mcts = MCTS(num_searches=5000)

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
