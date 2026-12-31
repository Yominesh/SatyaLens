"""The four models. Input: (batch, 3, 16, 112, 112), values 0 to 1.
Output: one logit per video, above 0 means AI-generated."""
import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.models.video import R2Plus1D_18_Weights, r2plus1d_18


def channel_values(values):
    return torch.tensor(values, dtype=torch.float32).view(1, 3, 1, 1, 1)


def frames_as_batch(x):
    """(batch, 3, frames, h, w) -> (batch * frames, 3, h, w)"""
    b, c, t, h, w = x.shape
    return x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)


class CNN(nn.Module):
    """ResNet-18 on every frame, then the average of the 16 outputs."""

    def __init__(self, pretrained=True):
        super().__init__()
        self.net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.net.fc = nn.Linear(512, 1)
        self.register_buffer('mean', channel_values([0.485, 0.456, 0.406]))
        self.register_buffer('std', channel_values([0.229, 0.224, 0.225]))

    def forward(self, x):
        b, _, t, _, _ = x.shape
        x = frames_as_batch((x - self.mean) / self.std)
        return self.net(x).view(b, t).mean(dim=1)


class CNNLSTM(nn.Module):
    """The trained CNN gives 512 features per frame and an LSTM reads them in order."""

    def __init__(self, cnn_weights=None):
        super().__init__()
        self.cnn = CNN(pretrained=False)
        if cnn_weights is not None:
            self.cnn.load_state_dict(cnn_weights)
        self.cnn.net.fc = nn.Identity()

        # only the last ResNet block is trained further
        for name, weight in self.cnn.net.named_parameters():
            weight.requires_grad = name.startswith('layer4')

        self.lstm = nn.LSTM(512, 256, batch_first=True)
        self.dropout = nn.Dropout(0.3)
        self.last = nn.Linear(256, 1)

    def forward(self, x):
        b, _, t, _, _ = x.shape
        x = frames_as_batch((x - self.cnn.mean) / self.cnn.std)
        features = self.cnn.net(x).view(b, t, 512)
        out, _ = self.lstm(features)
        return self.last(self.dropout(out[:, -1])).squeeze(1)


class CNN3D(nn.Module):
    """R(2+1)D-18 pretrained on Kinetics-400."""

    def __init__(self, pretrained=True):
        super().__init__()
        weights = R2Plus1D_18_Weights.KINETICS400_V1
        self.net = r2plus1d_18(weights=weights if pretrained else None)
        self.net.fc = nn.Linear(512, 1)
        normal = weights.transforms()
        self.register_buffer('mean', channel_values(normal.mean))
        self.register_buffer('std', channel_values(normal.std))

    def forward(self, x):
        return self.net((x - self.mean) / self.std).squeeze(1)


class MotionOnly(nn.Module):
    """Same network as CNN3D, but it only sees the difference between frames."""

    def __init__(self, scale, pretrained=True):
        super().__init__()
        weights = R2Plus1D_18_Weights.KINETICS400_V1 if pretrained else None
        self.net = r2plus1d_18(weights=weights)
        self.net.fc = nn.Linear(512, 1)
        self.register_buffer('scale', channel_values(scale))

    def forward(self, x):
        difference = x[:, :, 1:] - x[:, :, :-1]
        return self.net(difference / self.scale).squeeze(1)
