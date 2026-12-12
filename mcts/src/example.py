import math
import random
import numpy as np


class ConnectFour:

  def __init__(self):
    self.rows = 6
    self.cols = 7
    self.action_size = 7

  def get_initial_state(self):
    return np.zeros((self.rows, self.cols), dtype=int)

  def get_next_state(self, state, action, player):
    next_state = state.copy()
    # Find the lowest empty row in the chosen column
    row = np.max(np.where(next_state[:, action] == 0))
    next_state[row, action] = player
    return next_state

  def get_valid_moves(self, state):
    # A column is valid if its top row (row 0) is empty
    return (state[0] == 0).astype(int)

  def check_win(self, state, action):
    if action is None:
      return False
    row = np.min(np.where(state[:, action] != 0))
    player = state[row, action]

    # Check horizontal, vertical, and two diagonals
    directions = [(0, 1), (1, 0), (1, 1), (1, -1)]
    for dr, dc in directions:
      count = 1
      for sign in [1, -1]:
        r, c = row + sign * dr, action + sign * dc
        while (
            0 <= r < self.rows
            and 0 <= c < self.cols
            and state[r, c] == player
        ):
          count += 1
          r += sign * dr
          c += sign * dc
      if count >= 4:
        return True
    return False

  def get_value_and_terminated(self, state, action):
    if self.check_win(state, action):
      return 1, True
    if np.sum(self.get_valid_moves(state)) == 0:
      return 0, True  # Draw
    return 0, False


class Node:

  def __init__(self, game, state, parent=None, action_taken=None, player=1):
    self.game = game
    self.state = state
    self.parent = parent
    self.action_taken = action_taken
    self.player = player  # Player whose turn it is at this node

    self.children = []
    self.expandable_moves = game.get_valid_moves(state)
    self.visit_count = 0
    self.value_sum = 0

  def is_fully_expanded(self):
    return np.sum(self.expandable_moves) == 0 and len(self.children) > 0

  def select(self, c=1.41):
    best_child = None
    best_ucb = -float("inf")

    for child in self.children:
      # Negate child's Q-value because child's value is from the opponent's perspective
      q_value = -child.value_sum / child.visit_count
      u_value = c * math.sqrt(math.log(self.visit_count) / child.visit_count)
      ucb = q_value + u_value

      if ucb > best_ucb:
        best_ucb = ucb
        best_child = child
    return best_child

  def expand(self):
    # Pick a random untried move
    valid_indices = np.where(self.expandable_moves == 1)[0]
    action = random.choice(valid_indices)
    self.expandable_moves[action] = 0

    next_state = self.game.get_next_state(self.state, action, self.player)
    child = Node(
        self.game,
        next_state,
        parent=self,
        action_taken=action,
        player=-self.player,
    )
    self.children.append(child)
    return child

  def simulate(self):
    # Check if the move that created this node already ended the game
    value, is_terminal = self.game.get_value_and_terminated(
        self.state, self.action_taken
    )
    if is_terminal:
      # If terminal, the player who JUST moved (the parent) won, so it's -1 for current node's player
      return -value

    rollout_state = self.state.copy()
    rollout_player = self.player

    while True:
      valid_moves = self.game.get_valid_moves(rollout_state)
      valid_indices = np.where(valid_moves == 1)[0]
      action = random.choice(valid_indices)
      rollout_state = self.game.get_next_state(
          rollout_state, action, rollout_player
      )

      value, is_terminal = self.game.get_value_and_terminated(
          rollout_state, action
      )
      if is_terminal:
        # Return outcome relative to the player at the leaf node where simulation started
        return value if rollout_player == self.player else -value

      rollout_player = -rollout_player

  def backpropagate(self, value):
    self.value_sum += value
    self.visit_count += 1
    if self.parent is not None:
      # Flip value sign at every level up the tree
      self.parent.backpropagate(-value)


class MCTS:

  def __init__(self, game, num_searches=1000):
    self.game = game
    self.num_searches = num_searches

  def search(self, state, player):
    root = Node(self.game, state, player=player)

    for _ in range(self.num_searches):
      node = root

      # 1. Selection
      while node.is_fully_expanded():
        node = node.select()

      value, is_terminal = self.game.get_value_and_terminated(
          node.state, node.action_taken
      )

      if not is_terminal:
        # 2. Expansion
        node = node.expand()
        # 3. Simulation
        value = node.simulate()
      else:
        # Node is already terminal (previous player won or drew)
        value = -value

      # 4. Backpropagation
      node.backpropagate(value)

    # Pick the move with the highest visit count
    best_child = max(root.children, key=lambda c: c.visit_count)
    return best_child.action_taken


# --- Play against the AI in your terminal ---
if __name__ == "__main__":
  game = ConnectFour()
  mcts = MCTS(game, num_searches=1000)
  state = game.get_initial_state()
  player = 1  # Human = 1, AI = -1

  while True:
    print("\n" + str(state).replace("-1", "2"))
    print(" 0 1 2 3 4 5 6")

    if player == 1:
      valid = game.get_valid_moves(state)
      action = int(input("Your move (0-6): "))
      if valid[action] == 0:
        print("Invalid column!")
        continue
    else:
      print("AI is thinking...")
      action = mcts.search(state, player)

    state = game.get_next_state(state, action, player)
    value, is_terminal = game.get_value_and_terminated(state, action)

    if is_terminal:
      print("\n" + str(state).replace("-1", "2"))
      if value == 1:
        print(f"Player {1 if player == 1 else 2} wins!")
      else:
        print("It's a draw!")
      break

    player = -player
