"""The one model used in every run: the AOD-Net network followed by the haze-model inversion

    J = ReLU( u * (I - A) + A ),     u = 1/t

Only two things change between models:
  head      "aod":  u = ReLU(z), 3 channels.  With A = 1 this is exactly the official AOD-Net
                    (J = K(I - 1) + 1 with K = u, then the official final ReLU); "AOD-Net" in the paper.
            "phys": u = 1 + 9 sigmoid(z), one channel shared by R, G, B (t in (0.1, 1)); FixA in the paper.
  airlight  "1":    A = 1 (fixed).
            "dcp":  A from the dark channel prior, computed once per hazy image (no gradient).
            "true": the airlight used to synthesize the image (known only on OTS data).

Model names are "<head>_A<airlight>", e.g. aod_A1 (= AOD-Net), aod_Adcp, phys_Atrue.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

HEAD_CHANNELS = {"aod": 3, "phys": 1}
AIRLIGHTS = ("1", "dcp", "true")
MODELS = [f"{h}_A{a}" for h in HEAD_CHANNELS for a in AIRLIGHTS]


class AODNetwork(nn.Module):
    """AOD-Net's K-estimation module (five convolutions with concatenations), as in the official release."""

    def __init__(self, c_out=3):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 3, 1)
        self.conv2 = nn.Conv2d(3, 3, 3, padding=1)
        self.conv3 = nn.Conv2d(6, 3, 5, padding=2)
        self.conv4 = nn.Conv2d(6, 3, 7, padding=3)
        self.conv5 = nn.Conv2d(12, c_out, 3, padding=1)
        for m in self.children():
            nn.init.normal_(m.weight, 0.0, 0.02)  # Gaussian weights, as in the paper

    def forward(self, x):
        x1 = F.relu(self.conv1(x))
        x2 = F.relu(self.conv2(x1))
        x3 = F.relu(self.conv3(torch.cat((x1, x2), 1)))
        x4 = F.relu(self.conv4(torch.cat((x2, x3), 1)))
        return self.conv5(torch.cat((x1, x2, x3, x4), 1))  # raw output z


class Dehazer(nn.Module):
    def __init__(self, name="aod_A1", u0=None):
        """name: one of MODELS. u0: start every model at 1/t = u0 by setting conv5's bias
        (with small weights z is close to the bias); None keeps PyTorch's random bias."""
        super().__init__()
        self.name = name
        self.head, self.airlight = name.split("_A")
        assert self.head in HEAD_CHANNELS and self.airlight in AIRLIGHTS, name
        self.net = AODNetwork(HEAD_CHANNELS[self.head])
        if u0 is not None:
            bias = u0 if self.head == "aod" else math.log((u0 - 1) / (10 - u0))  # inverse of 1 + 9 sigmoid
            with torch.no_grad():
                self.net.conv5.bias.fill_(bias)

    def u(self, z):
        return F.relu(z) if self.head == "aod" else 1 + 9 * torch.sigmoid(z)

    def forward(self, I, A=None, return_param=False):
        """I: (B,3,H,W) in [0,1]. A: (B,3,1,1), needed for the "dcp" and "true" models."""
        if self.airlight == "1":
            A = 1.0
        elif A is None:
            raise ValueError(f"{self.name} needs the {self.airlight} airlight")
        u = self.u(self.net(I))
        J = F.relu(u * (I - A) + A)
        return (J, u) if return_param else J


def count_params(model):
    return sum(p.numel() for p in model.parameters())
