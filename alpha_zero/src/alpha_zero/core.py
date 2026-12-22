import copy
import math
import random
from collections import deque
from collections.abc import Callable

import numpy as np
import pyspiel
import torch
import torch.nn.functional as F
from torch import nn

# Check if GPU is available
print("CUDA available:", torch.cuda.is_available())
print("PyTorch CUDA version:", torch.version.cuda)
print("GPU count:", torch.cuda.device_count())

if torch.cuda.is_available():
    print("Active device index:", torch.cuda.current_device())
    print("GPU name:", torch.cuda.get_device_name(0))


# =====================================================================
# 1. BOARD ENCODING & SYMMETRY AUGMENTATION (Connect 4: 6 rows x 7 cols)
# =====================================================================
def encode_state(state: pyspiel.State) -> np.ndarray:
    """Converts OpenSpiel state into a canonical (2, 6, 7) float32 tensor.

    Channel 0: Current player's pieces (1.0 where present)
    Channel 1: Opponent's pieces (1.0 where present)
    """
    # OpenSpiel observation_tensor() for connect_four is [P0_planes(42), P1_planes(42), empty(42)]
    obs = np.asarray(state.observation_tensor(), dtype=np.float32).reshape(3, 6, 7)
    # Avoid np.stack overhead: slice the two player planes and copy into a
    # contiguous (2, 6, 7) buffer in the canonical current-player-first order.
    if state.current_player() == 0:
        return obs[:2].copy()
    return obs[1::-1].copy()


def flip_horizontal(
    board: np.ndarray, policy: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Exploits Connect 4 horizontal symmetry to double training examples."""
    flipped_board = np.flip(board, axis=2).copy()  # Flip width (columns 0..6)
    flipped_policy = np.flip(policy, axis=0).copy()
    return flipped_board, flipped_policy


# =====================================================================
# 2. NEURAL NETWORK ARCHITECTURE (AlphaZero ResNet)
# =====================================================================
class ResBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + residual)


class AlphaZeroNet(nn.Module):
    def __init__(
        self, num_res_blocks: int = 4, channels: int = 64, action_size: int = 7
    ):
        super().__init__()
        self.action_size = action_size
        # Initial convolutional block
        self.start_conv = nn.Sequential(
            nn.Conv2d(2, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
        )
        # Residual tower
        self.res_tower = nn.Sequential(
            *[ResBlock(channels) for _ in range(num_res_blocks)]
        )

        # Policy Head -> outputs raw logits over 7 columns
        self.policy_head = nn.Sequential(
            nn.Conv2d(channels, 2, kernel_size=1, bias=False),
            nn.BatchNorm2d(2),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(2 * 6 * 7, action_size),
        )

        # Value Head -> outputs scalar in [-1, 1]
        self.value_head = nn.Sequential(
            nn.Conv2d(channels, 1, kernel_size=1, bias=False),
            nn.BatchNorm2d(1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(1 * 6 * 7, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.res_tower(self.start_conv(x))
        policy_logits = self.policy_head(x)
        value = self.value_head(x).squeeze(-1)
        return policy_logits, value

    @torch.inference_mode()
    def predict_batch(
        self, states: list[pyspiel.State], device: torch.device
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate a batch of states in a single forward pass.

        Returns masked policy probabilities of shape (N, action_size) and values
        of shape (N,). Batching across parallel games is what keeps the GPU busy
        during MCTS self-play.
        """
        if not states:
            return (
                np.empty((0, self.action_size), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
            )
        if self.training:
            self.eval()

        boards = np.stack([encode_state(state) for state in states])
        encoded = torch.from_numpy(boards).to(device)
        logits, values = self(encoded)

        # Mask illegal moves before softmax. Build the tiny mask on the CPU and
        # transfer once with the batch instead of allocating per-state GPU tensors.
        mask = np.full((len(states), self.action_size), -np.inf, dtype=np.float32)
        for row, state in enumerate(states):
            mask[row, state.legal_actions()] = 0.0
        mask_t = torch.from_numpy(mask).to(device)
        probs = F.softmax(logits + mask_t, dim=-1).cpu().numpy()
        vals = values.cpu().numpy().astype(np.float32, copy=False)
        return probs, vals

    @torch.inference_mode()
    def predict(
        self, state: pyspiel.State, device: torch.device
    ) -> tuple[np.ndarray, float]:
        """Single-state inference wrapper returning masked probabilities and scalar value."""
        probs, values = self.predict_batch([state], device)
        return probs[0], float(values[0])


# =====================================================================
# 3. MONTE CARLO TREE SEARCH (Adapted directly from your MCTS code)
# =====================================================================
class Node:
    __slots__ = (
        "_state",
        "children",
        "current_player",
        "parent",
        "prev_action",
        "prior",
        "value_sum",
        "visit_count",
    )

    def __init__(
        self,
        state: pyspiel.State | None = None,
        parent: "Node | None" = None,
        prev_action: int | None = None,
        prior: float = 0.0,
    ):
        self._state = state
        self.parent = parent
        self.prev_action = prev_action
        self.prior = prior  # P(s, a) from neural network
        self.current_player = (
            state.current_player() if parent is None else 1 - parent.current_player
        )

        self.children: list[Node] = []
        self.visit_count: int = 0
        self.value_sum: float = 0.0

    @property
    def state(self) -> pyspiel.State:
        """Materialize the OpenSpiel state lazily.

        Expanding a node creates children for every legal move, but most of
        those branches are never visited by MCTS. Constructing all child states
        eagerly copies the game state ~7x per expansion; deferring it until a
        node is actually selected avoids that work and memory.
        """
        if self._state is None:
            self._state = self.parent.state.child(self.prev_action)
        return self._state

    def is_expanded(self) -> bool:
        return len(self.children) > 0


def make_puct(c_puct: float = 1.5) -> Callable[[Node], Node]:
    """PUCT selection strategy replacing UCB1."""

    def puct(node: Node) -> Node:
        best_children = []
        best_score = -math.inf
        sqrt_parent_visits = math.sqrt(node.visit_count)

        for child in node.children:
            # Flip child's Q-value sign to evaluate from current node's perspective
            if child.visit_count == 0:
                q_value = 0.0
            else:
                q_value = -child.value_sum / child.visit_count
            u_value = (
                c_puct * child.prior * (sqrt_parent_visits / (1 + child.visit_count))
            )
            score = q_value + u_value

            if score > best_score:
                best_score = score
                best_children = [child]
            elif score == best_score:
                best_children.append(child)

        if len(best_children) == 1:
            return best_children[0]
        return random.choice(best_children)

    return puct


class AlphaZeroMCTS:
    def __init__(
        self,
        model: AlphaZeroNet,
        device: torch.device,
        num_searches: int = 80,
        c_puct: float = 1.5,
        dirichlet_alpha: float = 1.0,
        dirichlet_epsilon: float = 0.25,
    ):
        self.model = model
        self.device = device
        self.num_searches = num_searches
        self.action_size = getattr(model, "action_size", 7)
        self.selection_strategy = make_puct(c_puct)
        self.dirichlet_alpha = dirichlet_alpha
        self.dirichlet_epsilon = dirichlet_epsilon

    def select(self, node: Node) -> Node:
        """Descends the tree using PUCT until reaching an unexpanded leaf."""
        current = node
        while current.children:
            current = self.selection_strategy(current)
        return current

    def _evaluate_and_expand(
        self, nodes: list[Node], add_noise_flags: list[bool]
    ) -> list[float]:
        """Evaluate a batch of leaves with one NN forward pass and expand them.

        Terminal leaves are resolved without touching the network. All
        non-terminal leaves are packed into a single batched forward pass.
        """
        values: list[float] = [0.0] * len(nodes)
        eval_indices: list[int] = []
        eval_states: list[pyspiel.State] = []

        for i, node in enumerate(nodes):
            state = node.state
            if state.is_terminal():
                values[i] = state.player_return(node.current_player)
            else:
                eval_indices.append(i)
                eval_states.append(state)

        if eval_states:
            priors_batch, values_batch = self.model.predict_batch(
                eval_states, self.device
            )
            for k, i in enumerate(eval_indices):
                node = nodes[i]
                state = eval_states[k]
                priors = priors_batch[k]
                values[i] = float(values_batch[k])
                legal_actions = state.legal_actions()

                # Add Dirichlet exploration noise at the root during self-play
                if add_noise_flags[i]:
                    noise = np.random.dirichlet(
                        [self.dirichlet_alpha] * len(legal_actions)
                    )
                    for idx, action in enumerate(legal_actions):
                        priors[action] = (1 - self.dirichlet_epsilon) * priors[
                            action
                        ] + self.dirichlet_epsilon * noise[idx]

                # Expand all legal actions; child states are materialized lazily
                children = node.children
                for action in legal_actions:
                    children.append(
                        Node(
                            parent=node,
                            prev_action=action,
                            prior=float(priors[action]),
                        )
                    )

        return values

    def expand_and_evaluate(self, node: Node, add_noise: bool = False) -> float:
        """Replaces random rollout: evaluates leaf with NN and expands all legal children."""
        return self._evaluate_and_expand([node], [add_noise])[0]

    def backpropagate(self, node: Node, value: float) -> None:
        """Your exact backpropagation loop, flipping signs at each ply."""
        current_node = node
        current_node.visit_count += 1
        current_node.value_sum += value
        node_player = node.current_player
        while current_node.parent is not None:
            current_node = current_node.parent
            current_node.visit_count += 1
            current_node.value_sum += (
                value if current_node.current_player == node_player else -value
            )

    def _choose_action(self, root: Node, temperature: float) -> tuple[int, np.ndarray]:
        """Build visit count distribution and sample the move to play."""
        counts = np.zeros(self.action_size, dtype=np.float32)
        for child in root.children:
            counts[child.prev_action] = child.visit_count

        if temperature == 0:
            best_actions = np.flatnonzero(counts == counts.max())
            chosen_action = int(np.random.choice(best_actions))
            pi = np.zeros(self.action_size, dtype=np.float32)
            pi[chosen_action] = 1.0
        else:
            counts_temp = counts ** (1.0 / temperature)
            pi = counts_temp / counts_temp.sum()
            chosen_action = int(np.random.choice(self.action_size, p=pi))

        return chosen_action, pi

    def search_batch(
        self,
        states: list[pyspiel.State],
        temperatures: float | list[float] = 1.0,
        add_noise: bool = False,
    ) -> tuple[list[int], list[np.ndarray]]:
        """Run independent MCTS searches in lockstep, batching NN evaluations.

        Each simulation selects one leaf per root, then all leaves from all
        games are evaluated together on the GPU. This turns many tiny batch-1
        forward passes into a handful of well-utilized batched passes.
        """
        n = len(states)
        if n == 0:
            return [], []
        if np.isscalar(temperatures):
            temperatures = [float(temperatures)] * n

        roots = [Node(state) for state in states]
        # Expand roots first so Dirichlet noise is always applied to root priors
        root_values = self._evaluate_and_expand(roots, [add_noise] * n)
        for root, value in zip(roots, root_values):
            self.backpropagate(root, value)

        for _ in range(self.num_searches - 1):
            leaves = [self.select(root) for root in roots]
            leaf_values = self._evaluate_and_expand(leaves, [False] * n)
            for leaf, value in zip(leaves, leaf_values):
                self.backpropagate(leaf, value)

        actions: list[int] = []
        policies: list[np.ndarray] = []
        for root, temperature in zip(roots, temperatures):
            action, pi = self._choose_action(root, temperature)
            actions.append(action)
            policies.append(pi)
        return actions, policies

    def search(
        self, state: pyspiel.State, temperature: float = 1.0, add_noise: bool = False
    ) -> tuple[int, np.ndarray]:
        """Runs MCTS simulations and returns (chosen_action, policy_target_pi)."""
        actions, policies = self.search_batch(
            [state], [temperature], add_noise=add_noise
        )
        return actions[0], policies[0]


# =====================================================================
# 4. SELF-PLAY, TRAINING LOOP & ARENA EVALUATION
# =====================================================================


class AlphaZeroTrainer:
    def __init__(
        self, game: pyspiel.Game, device: torch.device, parallel_games: int = 64
    ):
        self.game = game
        self.device = device
        self.parallel_games = parallel_games
        self.model = AlphaZeroNet(num_res_blocks=4, channels=64).to(device)
        # Weight decay implements the c * ||theta||^2 L2 penalty from the paper
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=1e-3, weight_decay=1e-4
        )
        self.replay_buffer: deque[tuple[np.ndarray, np.ndarray, float]] = deque(
            maxlen=30_000
        )

    def _run_self_play_games(self, num_games: int, mcts: AlphaZeroMCTS) -> None:
        """Plays num_games simultaneously, batching MCTS leaf evaluations on the GPU."""
        states = [self.game.new_initial_state() for _ in range(num_games)]
        histories: list[list[tuple[np.ndarray, np.ndarray, int]]] = [
            [] for _ in range(num_games)
        ]
        move_numbers = [0] * num_games
        active = list(range(num_games))

        while active:
            batch_states = [states[i] for i in active]
            boards = [encode_state(state) for state in batch_states]
            players = [state.current_player() for state in batch_states]
            temperatures = [
                # Temperature = 1.0 for first 10 moves (exploration), then 0 (exploitation)
                1.0 if move_numbers[i] < 10 else 0.0
                for i in active
            ]
            actions, policies = mcts.search_batch(
                batch_states, temperatures, add_noise=True
            )

            next_active = []
            for k, i in enumerate(active):
                histories[i].append((boards[k], policies[k], players[k]))
                states[i].apply_action(actions[k])
                move_numbers[i] += 1
                if states[i].is_terminal():
                    # Game finished: assign final outcome z (+1, 0, -1) from each
                    # state's player perspective
                    returns = states[i].returns()
                    for board, pi, player in histories[i]:
                        z = float(returns[player])
                        self.replay_buffer.append((board, pi, z))
                        # Add horizontally mirrored symmetry sample
                        flip_b, flip_p = flip_horizontal(board, pi)
                        self.replay_buffer.append((flip_b, flip_p, z))
                else:
                    next_active.append(i)
            active = next_active

    def execute_self_play_game(self, num_searches: int = 80) -> None:
        """Plays one full game against itself and stores (state, pi, z) tuples."""
        self.model.eval()
        mcts = AlphaZeroMCTS(self.model, self.device, num_searches=num_searches)
        self._run_self_play_games(1, mcts)

    def execute_self_play_games(self, num_games: int, num_searches: int = 80) -> None:
        """Plays num_games self-play games in parallel chunks sized for the GPU."""
        if num_games <= 0:
            return
        self.model.eval()
        mcts = AlphaZeroMCTS(self.model, self.device, num_searches=num_searches)
        remaining = num_games
        while remaining > 0:
            chunk = min(self.parallel_games, remaining)
            self._run_self_play_games(chunk, mcts)
            remaining -= chunk

    def train_step(self, batch_size: int = 128, epochs: int = 4) -> dict[str, float]:
        """Samples mini-batches and minimizes value and policy losses."""
        if len(self.replay_buffer) < batch_size:
            return {}

        self.model.train()
        total_v_loss, total_p_loss, steps = 0.0, 0.0, 0
        # Indexing a deque by random position is O(n); copy its references once
        # so random.sample works on a list instead.
        buffer = list(self.replay_buffer)
        for _ in range(epochs):
            batch = random.sample(buffer, batch_size)
            boards, pis, zs = zip(*batch)
            boards_t = torch.as_tensor(
                np.stack(boards), dtype=torch.float32, device=self.device
            )
            pis_t = torch.as_tensor(
                np.stack(pis), dtype=torch.float32, device=self.device
            )
            zs_t = torch.as_tensor(np.asarray(zs, dtype=np.float32), device=self.device)
            pred_logits, pred_values = self.model(boards_t)

            # Value Loss: Mean Squared Error (z - v)^2
            value_loss = F.mse_loss(pred_values, zs_t)
            # Policy Loss: Cross-Entropy -pi^T * log_softmax(logits)
            log_probs = F.log_softmax(pred_logits, dim=-1)
            policy_loss = -(pis_t * log_probs).sum(dim=-1).mean()
            loss = value_loss + policy_loss

            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()
            total_v_loss += value_loss.item()
            total_p_loss += policy_loss.item()
            steps += 1

        return {
            "value_loss": total_v_loss / steps,
            "policy_loss": total_p_loss / steps,
        }

    def pit_models(
        self, challenger: AlphaZeroNet, champion: AlphaZeroNet, num_games: int = 20
    ) -> float:
        """Evaluates challenger vs champion over num_games (alternating P1/P2)."""
        challenger.eval()
        champion.eval()
        mcts_challenger = AlphaZeroMCTS(challenger, self.device, num_searches=50)
        mcts_champion = AlphaZeroMCTS(champion, self.device, num_searches=50)
        challenger_score = 0.0

        # Play all arena games in lockstep so each side's moves are evaluated in batches.
        states = [self.game.new_initial_state() for _ in range(num_games)]
        challenger_players = [
            game_idx % 2
            for game_idx in range(num_games)  # Alternate who goes first
        ]
        active = list(range(num_games))

        while active:
            challenger_turn = [
                i for i in active if states[i].current_player() == challenger_players[i]
            ]
            champion_turn = [
                i for i in active if states[i].current_player() != challenger_players[i]
            ]
            actions: dict[int, int] = {}
            if challenger_turn:
                moves, _ = mcts_challenger.search_batch(
                    [states[i] for i in challenger_turn], 0.0, add_noise=False
                )
                for i, action in zip(challenger_turn, moves):
                    actions[i] = action
            if champion_turn:
                moves, _ = mcts_champion.search_batch(
                    [states[i] for i in champion_turn], 0.0, add_noise=False
                )
                for i, action in zip(champion_turn, moves):
                    actions[i] = action

            next_active = []
            for i in active:
                states[i].apply_action(actions[i])
                if states[i].is_terminal():
                    result = states[i].player_return(challenger_players[i])
                    if result == 1.0:
                        challenger_score += 1.0
                    elif result == 0.0:
                        challenger_score += 0.5
                else:
                    next_active.append(i)
            active = next_active

        return challenger_score / num_games

    def run(
        self,
        iterations: int = 30,
        games_per_iter: int = 25,
        num_searches: int = 80,
    ) -> AlphaZeroNet:
        best_model = copy.deepcopy(self.model)
        for it in range(1, iterations + 1):
            # 1. Self-Play Data Generation (always using current best model)
            self.model.load_state_dict(best_model.state_dict())
            self.execute_self_play_games(games_per_iter, num_searches=num_searches)

            # 2. Neural Network Training
            metrics = self.train_step(batch_size=128, epochs=5)

            # 3. Arena Gating (AlphaGo Zero / AlphaZero evaluation check)
            win_rate = self.pit_models(self.model, best_model, num_games=16)
            promoted = win_rate >= 0.55
            if promoted:
                best_model = copy.deepcopy(self.model)

            print(
                f"Iter {it:02d} | Buffer: {len(self.replay_buffer):5d} | "
                f"V-Loss: {metrics.get('value_loss', 0):.4f} | "
                f"P-Loss: {metrics.get('policy_loss', 0):.4f} | "
                f"Arena WinRate: {win_rate:.2%} {'[PROMOTED]' if promoted else ''}"
            )

        return best_model


# =====================================================================
# 5. MAIN EXECUTION & HUMAN PLAY
# =====================================================================

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training AlphaZero on Connect 4 using device: {device}")
    game = pyspiel.load_game("connect_four")
    trainer = AlphaZeroTrainer(game, device)
    # Run training loop (~2 mins on GPU, ~1-2 hours on CPU for strong play)
    trained_model = trainer.run(iterations=25, games_per_iter=25, num_searches=80)
    torch.save(trained_model.state_dict(), "alphazero_connect4.pt")

    # Play against the trained agent!
    state = game.new_initial_state()
    az_agent = AlphaZeroMCTS(trained_model, device, num_searches=200)
    while not state.is_terminal():
        print("\n" + str(state))
        print("0 1 2 3 4 5 6")
        if state.current_player() == 0:
            action = int(input("Your move (0-6): "))
            if action not in state.legal_actions():
                continue
        else:
            print("AlphaZero is thinking...")
            action, pi = az_agent.search(state, temperature=0.0, add_noise=False)
            print(f"Policy distribution: {np.round(pi, 2)}")
        state.apply_action(action)

    print("\n" + str(state))
    print("Final returns [P1, P2]:", state.returns())
