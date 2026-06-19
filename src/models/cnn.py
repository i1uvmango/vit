"""CNN baseline: a CIFAR-style ResNet (BasicBlock) sized to be comparable to
the ViT baseline in parameter count.

3 stages of channels [64, 128, 256], 2 BasicBlocks each, 3x3 stem and NO
initial max-pool (standard adaptation of ResNet for 32x32 inputs). This lands
around ~2.8M params, in the same ballpark as the ~3.3M ViT baseline, which is
what makes the CNN-vs-ViT comparison fair (param counts are reported in Fig 5c).
"""
import torch.nn as nn


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        return self.relu(out)


class ResNetCIFAR(nn.Module):
    def __init__(self, channels=(64, 128, 256), blocks=(2, 2, 2), num_classes=10):
        super().__init__()
        self.in_ch = channels[0]
        self.stem = nn.Sequential(
            nn.Conv2d(3, channels[0], 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(channels[0]),
            nn.ReLU(inplace=True),
        )
        stages = []
        for i, (c, n) in enumerate(zip(channels, blocks)):
            stride = 1 if i == 0 else 2  # downsample at the start of each stage except the first
            stages.append(self._make_stage(c, n, stride))
        self.stages = nn.Sequential(*stages)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(channels[-1], num_classes)

    def _make_stage(self, out_ch, n_blocks, stride):
        layers = [BasicBlock(self.in_ch, out_ch, stride)]
        self.in_ch = out_ch
        for _ in range(n_blocks - 1):
            layers.append(BasicBlock(out_ch, out_ch, 1))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.stages(x)
        x = self.pool(x).flatten(1)
        return self.fc(x)


def build_cnn(num_classes=10) -> ResNetCIFAR:
    return ResNetCIFAR(channels=(64, 128, 256), blocks=(2, 2, 2), num_classes=num_classes)
