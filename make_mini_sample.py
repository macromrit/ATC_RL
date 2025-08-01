#!/usr/bin/env python3
"""
make_mini_sample.py
Creates a synthetic mini-dataset (~2 MB) that looks like TartanAviation
but is pure random numbers.  Good for fast integration tests.
"""

import numpy as np
import torch
from pathlib import Path
from torch_geometric.data import Data

# ------------------------------------------------------------------
# 0.  Constants
# ------------------------------------------------------------------
N_AIRCRAFT = 60
T_STEPS    = 300          # 5 minutes @ 1 Hz
ARP        = np.array([0.0, 0.0, 0.0])  # airport reference point (km)
SEED       = 42

# directories (same layout as real pipeline)
ROOT       = Path("tartan_marl")
INTERIM    = ROOT / "data" / "interim"
PROCESSED  = ROOT / "data" / "processed" / "graphs"
for d in (INTERIM, PROCESSED):
    d.mkdir(parents=True, exist_ok=True)

np.random.seed(SEED)
torch.manual_seed(SEED)

# ------------------------------------------------------------------
# 1.  Generate trajectories
# ------------------------------------------------------------------
trajectories = []

for i in range(N_AIRCRAFT):
    # random initial state
    pos0 = np.random.normal(0, 20, 3)          # km
    vel0 = np.random.normal(0, 2, 3)           # km/min
    # smooth random walk
    pos = [pos0.copy()]
    vel = [vel0.copy()]
    for _ in range(T_STEPS - 1):
        # small acceleration noise
        acc = np.random.normal(0, 0.05, 3)
        vel[-1] += acc
        pos[-1] += vel[-1] * 1/60              # 1 second step
        pos.append(pos[-1].copy())
        vel.append(vel[-1].copy())
    pos = np.stack(pos)
    vel = np.stack(vel)

    traj = dict(
        icao24=f"A{str(i).zfill(4)}",
        t=np.arange(T_STEPS),
        pos=pos,
        vel=vel
    )
    trajectories.append(traj)

# save
torch.save(trajectories, INTERIM / "trajectories_day.pkl")

# ------------------------------------------------------------------
# 2.  Build graph snapshots (first 10 timesteps only)
# ------------------------------------------------------------------
def lateral_distance(p1, p2):
    return np.linalg.norm(p1[:2] - p2[:2])

def build_graph(t_idx):
    x_list, edge_src, edge_dst, edge_attr_list = [], [], [], []
    # 1. nodes
    for tr in trajectories:
        p = tr["pos"][t_idx]
        v = tr["vel"][t_idx]
        heading = np.arctan2(v[1], v[0])
        node_vec = np.concatenate([
            p - ARP,                # relative position
            v,                      # velocity
            [np.cos(heading), np.sin(heading)],
            [v[2]]                  # vertical rate
        ])
        x_list.append(torch.tensor(node_vec, dtype=torch.float32))

    x = torch.stack(x_list)

    # 2. edges
    for i, tr_i in enumerate(trajectories):
        for j, tr_j in enumerate(trajectories):
            if i == j:
                continue
            d   = lateral_distance(tr_i["pos"][t_idx], tr_j["pos"][t_idx])
            dh  = abs(tr_i["pos"][t_idx, 2] - tr_j["pos"][t_idx, 2])
            if d < 5 * 1.852 and dh < 1000 * 0.3048:  # 5 NM, 1000 ft
                edge_src.append(i)
                edge_dst.append(j)
                # edge features
                v_rel = tr_j["vel"][t_idx] - tr_i["vel"][t_idx]
                cpa_time = d / (np.linalg.norm(v_rel[:2]) + 1e-6)
                bearing = np.arctan2(
                    tr_j["pos"][t_idx, 1] - tr_i["pos"][t_idx, 1],
                    tr_j["pos"][t_idx, 0] - tr_i["pos"][t_idx, 0]
                )
                edge_vec = torch.tensor([
                    d, dh,
                    np.linalg.norm(v_rel),
                    cpa_time,
                    np.cos(bearing), np.sin(bearing)
                ], dtype=torch.float32)
                edge_attr_list.append(edge_vec)

    edge_index = torch.tensor([edge_src, edge_dst], dtype=torch.long)
    edge_attr  = torch.stack(edge_attr_list) if edge_attr_list else torch.empty((0, 6))

    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)

# build and save 10 timesteps
for t in range(10):
    g = build_graph(t)
    torch.save(g, PROCESSED / f"2023-05-15_12:00:{str(t).zfill(2)}.pt")

print("Mini-sample ready in", ROOT.resolve())