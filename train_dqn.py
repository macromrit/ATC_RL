import os
os.makedirs("runs", exist_ok=True)

import random, torch, numpy as np, gymnasium as gym
from collections import deque
from env_graph import GraphEnv
from agent_models import MLPQNet



import itertools, numpy as np
ACTION_GRID = np.array(list(itertools.product(*[np.linspace(-1,1,3)]*3)))
# ACTION_GRID shape (27,3)

device = "cuda" if torch.cuda.is_available() else "cpu"
NUM_EPISODES = 100
BATCH_SIZE   = 64
GAMMA        = 0.99
EPS_START, EPS_END, EPS_DECAY = 1.0, 0.05, 200
LR = 1e-3

# env = GraphEnv("tartan_marl/data/processed/graphs")
# n_agents = env.n_agents  # will be 60 in the mini sample

# 1. Build & reset once to populate n_agents
env = GraphEnv("tartan_marl/data/processed/graphs")
obs, _ = env.reset()          # <-- this loads the first graph
n_agents = env.n_agents       # now it is 60

# one Q-network per agent (could be shared)
q_nets = {i: MLPQNet().to(device) for i in range(n_agents)}
targets= {i: MLPQNet().to(device) for i in range(n_agents)}
optimizers = {i: torch.optim.Adam(q_nets[i].parameters(), lr=LR) for i in range(n_agents)}

replay = {i: deque(maxlen=5000) for i in range(n_agents)}

def select_action(obs, eps):
    actions = {}
    for i, ob in obs.items():
        if random.random() < eps:
            a = random.randint(0, 26)
        else:
            with torch.no_grad():
                q = q_nets[i](torch.tensor(ob, device=device).float())
                a = q.argmax().item()
        actions[i] = a
    return actions

for episode in range(1, NUM_EPISODES+1):
    obs, _ = env.reset()
    eps = EPS_END + (EPS_START - EPS_END) * np.exp(-episode / EPS_DECAY)
    episode_return = 0.0

    while True:
        acts = select_action(obs, eps)
        next_obs, rewards, terminated, truncated, _ = env.step({
            i: ACTION_GRID[a] for i, a in acts.items()
        })
        done = terminated["__all__"]

        # store transitions
        for i in obs:
            replay[i].append((
                obs[i], acts[i], rewards[i],
                next_obs[i], terminated[i] or truncated[i]
            ))

        obs = next_obs
        episode_return += sum(rewards.values())

        # training step
        for i in range(n_agents):
            if len(replay[i]) < BATCH_SIZE:
                continue
            batch = random.sample(replay[i], BATCH_SIZE)
            s,a,r,s2,d = zip(*batch)
            s  = torch.tensor(np.array(s),  device=device, dtype=torch.float32)
            a  = torch.tensor(a,            device=device, dtype=torch.long)
            r  = torch.tensor(r,            device=device, dtype=torch.float32)
            s2 = torch.tensor(np.array(s2), device=device, dtype=torch.float32)
            d  = torch.tensor(d,            device=device, dtype=torch.float32)

            q_pred = q_nets[i](s).gather(1, a.unsqueeze(1)).squeeze()
            q_next = targets[i](s2).max(1)[0].detach()
            target = r + GAMMA * q_next * (1 - d)
            loss = (q_pred - target).pow(2).mean()

            optimizers[i].zero_grad()
            loss.backward()
            optimizers[i].step()

        if done:
            break

    # soft update targets
    for i in range(n_agents):
        for tp, qp in zip(targets[i].parameters(), q_nets[i].parameters()):
            tp.data.copy_(0.995 * tp.data + 0.005 * qp.data)

    print(f"Ep {episode:3d} | return={episode_return:8.2f} | eps={eps:.3f}")

# save
torch.save({i: q_nets[i].state_dict() for i in range(n_agents)}, "runs/dqn_mini.pt")