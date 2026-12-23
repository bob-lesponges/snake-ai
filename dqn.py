"""DQN : un réseau de neurones qui apprend à noter les actions de Snake.

La note d'une action dans un état s'appelle sa valeur Q : le total des récompenses
que l'agent espère obtenir ensuite s'il choisit cette action.
"""

import random
from pathlib import Path

import numpy as np
import torch
from torch import nn

from env import ACTION_NAMES, STATE_NAMES, SnakeEnv

MODEL_PATH = Path("runs/dqn.pt")

# Sur un réseau aussi petit, répartir le calcul sur plusieurs cœurs coûte plus
# de temps qu'il n'en fait gagner.
torch.set_num_threads(1)


class QNetwork(nn.Module):
    """11 valeurs en entrée, 128 neurones au milieu, 3 valeurs Q en sortie."""

    def __init__(self, hidden: int = 128):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(len(STATE_NAMES), hidden),
            nn.ReLU(),
            nn.Linear(hidden, len(ACTION_NAMES)),
        )

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        return self.layers(states)

    @torch.no_grad()  # ici on se sert du réseau, on ne l'entraîne pas
    def q_values(self, state: np.ndarray) -> list[float]:
        """Les 3 valeurs Q d'un seul état, dans l'ordre de ACTION_NAMES."""
        return self(torch.from_numpy(state)).tolist()

    def best_action(self, state: np.ndarray) -> int:
        q = self.q_values(state)
        return q.index(max(q))


class ReplayBuffer:
    """Les derniers pas joués. Une fois plein, le plus récent remplace le plus ancien."""

    def __init__(self, capacity: int, seed: int | None = None):
        self.capacity = capacity
        self.rng = np.random.default_rng(seed)
        self.states = np.zeros((capacity, len(STATE_NAMES)), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_states = np.zeros_like(self.states)
        self.terminated = np.zeros(capacity, dtype=np.float32)
        self.position = 0
        self.size = 0

    def __len__(self) -> int:
        return self.size

    def add(self, state, action, reward, next_state, terminated) -> None:
        i = self.position
        self.states[i] = state
        self.actions[i] = action
        self.rewards[i] = reward
        self.next_states[i] = next_state
        self.terminated[i] = terminated
        self.position = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> tuple[torch.Tensor, ...]:
        """Tire des pas au hasard, pour mélanger des moments de parties différentes."""
        i = self.rng.integers(self.size, size=batch_size)
        columns = (
            self.states, self.actions, self.rewards, self.next_states, self.terminated
        )
        return tuple(torch.from_numpy(column[i]) for column in columns)


class DQNAgent:
    def __init__(
        self,
        learning_rate: float = 1e-3,
        gamma: float = 0.9,
        batch_size: int = 64,
        buffer_size: int = 50_000,
        target_every: int = 1_000,
        seed: int | None = None,
    ):
        if seed is not None:
            torch.manual_seed(seed)  # poids de départ du réseau
        self.rng = random.Random(seed)
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_every = target_every
        self.updates = 0

        self.network = QNetwork()
        self.target = QNetwork()
        self.target.load_state_dict(self.network.state_dict())
        self.buffer = ReplayBuffer(buffer_size, seed)
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=learning_rate)

    def act(self, state: np.ndarray, epsilon: float) -> int:
        """Joue au hasard avec la probabilité epsilon, sinon la meilleure action connue."""
        if self.rng.random() < epsilon:
            return self.rng.randrange(len(ACTION_NAMES))
        return self.network.best_action(state)

    def targets(self, rewards, next_states, terminated) -> torch.Tensor:
        """Valeurs Q visées : récompense reçue + gamma x meilleure valeur Q ensuite.

        Après une mort il n'y a pas de suite, donc il ne reste que la récompense.
        """
        with torch.no_grad():
            best_next = self.target(next_states).max(dim=1).values
        return rewards + self.gamma * best_next * (1 - terminated)

    def learn(self) -> float:
        """Corrige un peu le réseau sur un lot de pas. Renvoie l'erreur moyenne."""
        states, actions, rewards, next_states, terminated = self.buffer.sample(
            self.batch_size
        )
        # Le réseau note les 3 actions ; on garde la note de celle qui a été jouée.
        predicted = self.network(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        wanted = self.targets(rewards, next_states, terminated)

        loss = nn.functional.smooth_l1_loss(predicted, wanted)
        self.optimizer.zero_grad()
        loss.backward()  # dans quel sens bouger chaque poids pour réduire l'erreur
        self.optimizer.step()  # les bouger un peu dans ce sens

        self.updates += 1
        if self.updates % self.target_every == 0:
            self.target.load_state_dict(self.network.state_dict())
        return loss.item()


def evaluate(network: QNetwork, episodes: int, seed: int) -> list[int]:
    """Scores de plusieurs parties jouées sans exploration."""
    env = SnakeEnv()
    scores = []
    for episode in range(episodes):
        state, info = env.reset(seed=seed if episode == 0 else None)
        done = False
        while not done:
            state, _, terminated, truncated, info = env.step(network.best_action(state))
            done = terminated or truncated
        scores.append(info["score"])
    return scores


def save_model(network: QNetwork, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Écrire à côté puis renommer : le fichier est toujours complet, même si
    # dqn_agent.py le lit pendant l'entraînement.
    temporary = path.with_suffix(".tmp")
    torch.save(network.state_dict(), temporary)
    temporary.replace(path)


def load_model(path: Path) -> QNetwork:
    network = QNetwork()
    network.load_state_dict(torch.load(path, weights_only=True))
    return network
