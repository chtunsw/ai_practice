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
    obs = np.array(state.observation_tensor(), dtype=np.float32).reshape(3, 6, 7)
    player = state.current_player()
    if player == 0:
        return np.stack([obs[0], obs[1]], axis=0)
    else:
        return np.stack([obs[1], obs[0]], axis=0)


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

    @torch.no_grad()
    def predict(
        self, state: pyspiel.State, device: torch.device
    ) -> tuple[np.ndarray, float]:
        """Single-state inference wrapper returning masked probabilities and scalar value."""
        self.eval()
        encoded = torch.from_numpy(encode_state(state)).unsqueeze(0).to(device)
        logits, value = self(encoded)

        # Mask illegal moves before softmax
        legal_actions = state.legal_actions()
        mask = torch.full_like(logits, float("-inf"))
        mask[0, legal_actions] = 0.0
        probs = F.softmax(logits + mask, dim=-1).squeeze(0).cpu().numpy()

        return probs, float(value.item())


# =====================================================================
# 3. MONTE CARLO TREE SEARCH (Adapted directly from your MCTS code)
# =====================================================================
class Node:
    def __init__(
        self,
        state: pyspiel.State,
        parent: "Node | None" = None,
        prev_action: int | None = None,
        prior: float = 0.0,
    ):
        self.state = state
        self.parent = parent
        self.prev_action = prev_action
        self.prior = prior  # P(s, a) from neural network
        self.current_player = (
            state.current_player() if parent is None else 1 - parent.current_player
        )

        self.children: list[Node] = []
        self.visit_count: int = 0
        self.value_sum: float = 0.0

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
            q_value = (
                0.0 if child.visit_count == 0 else -child.value_sum / child.visit_count
            )
            u_value = (
                c_puct * child.prior * (sqrt_parent_visits / (1 + child.visit_count))
            )
            score = q_value + u_value

            if score > best_score:
                best_score = score
                best_children = [child]
            elif score == best_score:
                best_children.append(child)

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
        self.selection_strategy = make_puct(c_puct)
        self.dirichlet_alpha = dirichlet_alpha
        self.dirichlet_epsilon = dirichlet_epsilon

    def select(self, node: Node) -> Node:
        """Descends the tree using PUCT until reaching an unexpanded leaf."""
        current = node
        while current.is_expanded():
            current = self.selection_strategy(current)
        return current

    def expand_and_evaluate(self, node: Node, add_noise: bool = False) -> float:
        """Replaces random rollout: evaluates leaf with NN and expands all legal children."""
        if node.state.is_terminal():
            return node.state.player_return(node.current_player)

        priors, value = self.model.predict(node.state, self.device)
        legal_actions = node.state.legal_actions()

        # Add Dirichlet exploration noise at the root during self-play
        if add_noise:
            noise = np.random.dirichlet([self.dirichlet_alpha] * len(legal_actions))
            for idx, action in enumerate(legal_actions):
                priors[action] = (1 - self.dirichlet_epsilon) * priors[
                    action
                ] + self.dirichlet_epsilon * noise[idx]

        # Expand all legal actions simultaneously
        for action in legal_actions:
            child = Node(
                state=node.state.child(action),
                parent=node,
                prev_action=action,
                prior=float(priors[action]),
            )
            node.children.append(child)

        return value

    def backpropagate(self, node: Node, value: float) -> None:
        """Your exact backpropagation loop, flipping signs at each ply."""
        current_node = node
        current_node.visit_count += 1
        current_node.value_sum += value
        while current_node.parent:
            current_node = current_node.parent
            current_node.visit_count += 1
            current_node.value_sum += (
                value if current_node.current_player == node.current_player else -value
            )

    def search(
        self, state: pyspiel.State, temperature: float = 1.0, add_noise: bool = False
    ) -> tuple[int, np.ndarray]:
        """Runs MCTS simulations and returns (chosen_action, policy_target_pi)."""
        root = Node(state)
        # Expand root first so Dirichlet noise is always applied to root priors
        root_val = self.expand_and_evaluate(root, add_noise=add_noise)
        self.backpropagate(root, root_val)

        for _ in range(self.num_searches - 1):
            leaf = self.select(root)
            value = self.expand_and_evaluate(leaf, add_noise=False)
            self.backpropagate(leaf, value)

        # Build visit count distribution over all 7 columns
        counts = np.zeros(7, dtype=np.float32)
        for child in root.children:
            counts[child.prev_action] = child.visit_count

        if temperature == 0:
            best_actions = np.flatnonzero(counts == counts.max())
            chosen_action = int(np.random.choice(best_actions))
            pi = np.zeros(7, dtype=np.float32)
            pi[chosen_action] = 1.0
        else:
            counts_temp = counts ** (1.0 / temperature)
            pi = counts_temp / counts_temp.sum()
            chosen_action = int(np.random.choice(7, p=pi))

        return chosen_action, pi


# =====================================================================
# 4. SELF-PLAY, TRAINING LOOP & ARENA EVALUATION
# =====================================================================


class AlphaZeroTrainer:
    def __init__(self, game: pyspiel.Game, device: torch.device):
        self.game = game
        self.device = device
        self.model = AlphaZeroNet(num_res_blocks=4, channels=64).to(device)
        # Weight decay implements the c * ||theta||^2 L2 penalty from the paper
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=1e-3, weight_decay=1e-4
        )
        self.replay_buffer: deque[tuple[np.ndarray, np.ndarray, float]] = deque(
            maxlen=30_000
        )

    def execute_self_play_game(self, num_searches: int = 80) -> None:
        """Plays one full game against itself and stores (state, pi, z) tuples."""
        mcts = AlphaZeroMCTS(self.model, self.device, num_searches=num_searches)
        state = self.game.new_initial_state()
        game_history: list[tuple[np.ndarray, np.ndarray, int]] = []
        move_number = 0

        while not state.is_terminal():
            # Temperature = 1.0 for first 10 moves (exploration), then 0 (exploitation)
            temp = 1.0 if move_number < 10 else 0.0
            canonical_board = encode_state(state)
            current_player = state.current_player()
            action, pi = mcts.search(state, temperature=temp, add_noise=True)
            game_history.append((canonical_board, pi, current_player))
            state.apply_action(action)
            move_number += 1

        # Game finished: assign final outcome z (+1, 0, -1) from each state's player perspective
        returns = state.returns()
        for board, pi, player in game_history:
            z = float(returns[player])
            self.replay_buffer.append((board, pi, z))
            # Add horizontally mirrored symmetry sample
            flip_b, flip_p = flip_horizontal(board, pi)
            self.replay_buffer.append((flip_b, flip_p, z))

    def train_step(self, batch_size: int = 128, epochs: int = 4) -> dict[str, float]:
        """Samples mini-batches and minimizes value and policy losses."""
        if len(self.replay_buffer) < batch_size:
            return {}

        self.model.train()
        total_v_loss, total_p_loss, steps = 0.0, 0.0, 0
        for _ in range(epochs):
            batch = random.sample(self.replay_buffer, batch_size)
            boards, pis, zs = zip(*batch)
            boards_t = torch.tensor(
                np.array(boards), dtype=torch.float32, device=self.device
            )
            pis_t = torch.tensor(np.array(pis), dtype=torch.float32, device=self.device)
            zs_t = torch.tensor(np.array(zs), dtype=torch.float32, device=self.device)
            pred_logits, pred_values = self.model(boards_t)

            # Value Loss: Mean Squared Error (z - v)^2
            value_loss = F.mse_loss(pred_values, zs_t)
            # Policy Loss: Cross-Entropy -pi^T * log_softmax(logits)
            log_probs = F.log_softmax(pred_logits, dim=-1)
            policy_loss = -(pis_t * log_probs).sum(dim=-1).mean()
            loss = value_loss + policy_loss

            self.optimizer.zero_grad()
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
        mcts_challenger = AlphaZeroMCTS(challenger, self.device, num_searches=50)
        mcts_champion = AlphaZeroMCTS(champion, self.device, num_searches=50)
        challenger_score = 0.0

        for game_idx in range(num_games):
            state = self.game.new_initial_state()
            challenger_player = game_idx % 2  # Alternate who goes first
            while not state.is_terminal():
                if state.current_player() == challenger_player:
                    action, _ = mcts_challenger.search(
                        state, temperature=0.0, add_noise=False
                    )
                else:
                    action, _ = mcts_champion.search(
                        state, temperature=0.0, add_noise=False
                    )
                state.apply_action(action)

            result = state.player_return(challenger_player)
            if result == 1.0:
                challenger_score += 1.0
            elif result == 0.0:
                challenger_score += 0.5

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
            for _ in range(games_per_iter):
                self.execute_self_play_game(num_searches=num_searches)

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
    # Run training loop (~15-30 mins on GPU, ~1-2 hours on CPU for strong play)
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
