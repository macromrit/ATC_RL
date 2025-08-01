import torch, torch.nn as nn

class MLPQNet(nn.Module):
    """
    Small MLP that consumes a 9-D node feature and outputs Q values
    for 3 continuous actions.  We'll discretise each action dim into 3 levels.
    => 3^3 = 27 discrete actions.
    """
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(9, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 27)   # 27 Q-values
        )

    def forward(self, obs):
        return self.net(obs)