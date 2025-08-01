import torch, gymnasium as gym
from torch_geometric.data import Data
from pathlib import Path
import numpy as np

class GraphEnv(gym.Env):
    """
    Very small wrapper: serves one graph per step.
    Action: 3-D continuous [-1,1]  (turn, climb, accel)
    Reward: dense separation reward + small control penalty
    """
    def __init__(self, graphs_dir: str):
        self.graph_files = sorted(Path(graphs_dir).glob("*.pt"))
        assert self.graph_files, "No .pt files found"
        self.current_step = 0
        self.graph = None
        self.n_agents = None

        # gym spaces
        self.action_space = gym.spaces.Box(-1., 1., (3,), dtype="float32")
        # obs = node feature vector (length 9)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (9,), dtype="float32")

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        self.graph = torch.load(self.graph_files[0], weights_only=False)
        self.n_agents = self.graph.x.size(0)
        # return a dict keyed by agent id
        obs = {i: self.graph.x[i].numpy() for i in range(self.n_agents)}
        return obs, {}

    def step(self, actions):
        """
        actions: dict {agent_id: np.ndarray(3)}
        """
        reward = {}
        terminated = {"__all__": False}
        truncated  = {"__all__": False}

        # very simple reward -------------------------------------------------
        edge_index = self.graph.edge_index
        edge_attr  = self.graph.edge_attr
        pos = self.graph.x[:, :3]  # km

        # per-agent reward
        for i in range(self.n_agents):
            r = 0.0
            # find edges touching node i
            mask = (edge_index[0] == i) | (edge_index[1] == i)
            if mask.any():
                dists = edge_attr[mask, 0]  # lateral distance
                r += np.tanh((dists - 5.0) / 5.0).mean()  # positive if far
            r -= 0.01 * np.linalg.norm(actions[i])        # control effort
            reward[i] = float(r)

        # advance graph
        self.current_step += 1
        done = self.current_step >= len(self.graph_files)
        terminated = {i: done for i in range(self.n_agents)}
        terminated["__all__"] = done
        truncated  = terminated.copy()

        # load next graph or repeat last one (for demo)
        if not done:
            self.graph = torch.load(self.graph_files[self.current_step], weights_only=False)

        obs = {i: self.graph.x[i].numpy() for i in range(self.n_agents)}
        return obs, reward, terminated, truncated, {}