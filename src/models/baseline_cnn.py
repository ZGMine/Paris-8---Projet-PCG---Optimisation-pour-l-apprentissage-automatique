import torch.nn as nn


class SimpleCNN(nn.Module):
    def __init__(self, channels=(16, 32, 64, 64), dropout=0.15):
        super().__init__()
        kernels = (15, 7, 5, 5)
        pools = (4, 4, 2, 1)
        layers, c_in = [], 1
        for c, k, p in zip(channels, kernels, pools):
            layers += [nn.Conv1d(c_in, c, k, padding=k // 2),
                       nn.BatchNorm1d(c),
                       nn.ReLU()]
            if p > 1:
                layers.append(nn.MaxPool1d(p))
            c_in = c
        self.features = nn.Sequential(*layers)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(c_in, 1)

    def forward(self, x):
        t = self.features(x)
        return self.head(self.drop(t.mean(-1))).squeeze(-1)