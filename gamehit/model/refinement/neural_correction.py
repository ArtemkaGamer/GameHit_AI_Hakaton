from gamehit.model.evidence import joint_features as jd
import torch as torch
import torch.nn as nn
import numpy as np
from gamehit.model.refinement.neural_features import features


class Net(nn.Module):

    def __init__(self, d):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(d, 32), nn.LayerNorm(32), nn.GELU(), nn.Linear(32, 16), nn.GELU())
        self.reconstruct = nn.Linear(16, 7)
        self.head = nn.Linear(16, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        return self.head(self.encoder(x)).flatten()


def predict(m, a):
    torch.set_num_threads(1)
    v = features(a, m['pre'], m['knots'])
    X = np.clip((jd.features(a, m['pre']) - m['mu']) / m['sd'], -6, 6)
    z = m['lr'].decision_function(X)
    t = torch.from_numpy(v)
    ds = []
    with torch.inference_mode():
        for w in m['weights']:
            net = Net(v.shape[1])
            net.load_state_dict({k: torch.from_numpy(x) for k, x in w.items()})
            net.eval()
            ds.append(net(t).numpy())
    u = np.clip((np.array(ds[:4]) + np.array(ds[4:])) / 2, -1, 1)
    return (z, np.vstack([u, u[2] - u[0], u[3] - u[1]]))


