"""
models.py - the three architectures the agent can pick from (see space.py).
All take 3-channel images of size 28 or 64 and output 9 class scores.
"""
import warnings
warnings.filterwarnings("ignore")   # torchvision prints a harmless image-extension warning on this Mac
import torch.nn as nn
import torchvision

N_CLASSES = 9


def conv_block(c_in, c_out, n_convs=1):
    layers = []
    for i in range(n_convs):
        layers += [nn.Conv2d(c_in if i == 0 else c_out, c_out, 3, padding=1, bias=False),
                   nn.BatchNorm2d(c_out), nn.ReLU(inplace=True)]
    layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers)


def cnn(width, dropout, n_convs, n_blocks):
    channels = [width * 2 ** i for i in range(n_blocks)]
    blocks, c_in = [], 3
    for c_out in channels:
        blocks.append(conv_block(c_in, c_out, n_convs))
        c_in = c_out
    return nn.Sequential(*blocks, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout),
                         nn.Linear(c_in, N_CLASSES))


def build_model(cfg):
    arch = cfg["arch"]
    if arch == "tiny_cnn":
        return cnn(cfg["width"], cfg["dropout"], n_convs=1, n_blocks=3)
    if arch == "deeper_cnn":
        return cnn(cfg["width"], cfg["dropout"], n_convs=2, n_blocks=4)
    if arch == "resnet18_small":
        net = torchvision.models.resnet18(weights=None, num_classes=N_CLASSES)
        net.conv1 = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)   # keep detail in tiny images
        if cfg["resolution"] < 64:
            net.maxpool = nn.Identity()
        return net
    raise ValueError(f"unknown arch {arch}")
