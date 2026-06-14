import torch
import torch.nn as nn
import sys
import os
# Add parent directory to path to import utils
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.nn import init_weights_


def get_activation(name, **kwargs):
    """根据名字返回对应的激活函数"""
    name = name.lower()
    if name == 'relu':
        return nn.ReLU(inplace=True)
    elif name == 'leakyrelu':
        return nn.LeakyReLU(negative_slope=kwargs.get('negative_slope', 0.1),
                            inplace=True)
    elif name == 'gelu':
        return nn.GELU()
    elif name == 'silu' or name == 'swish':
        return nn.SiLU(inplace=True)
    elif name == 'elu':
        return nn.ELU(alpha=kwargs.get('alpha', 1.0), inplace=True)
    elif name == 'tanh':
        return nn.Tanh()
    elif name == 'sigmoid':
        return nn.Sigmoid()
    else:
        raise ValueError(f"不支持的激活函数: {name}")


class MyCNN(nn.Module):
    def __init__(self, num_classes=10, use_bn=True, use_dropout=True,
                 dropout_rate=0.3, base_channels=64, activation='relu'):
        super().__init__()
        c = base_channels

        # 特征提取层
        self.block1 = self._make_block(3, c, use_bn, use_dropout, dropout_rate, activation)
        self.block2 = self._make_block(c, 2*c, use_bn, use_dropout, dropout_rate, activation)
        self.block3 = self._make_block(2*c, 4*c, use_bn, use_dropout, dropout_rate, activation)
        self.block4 = self._make_block(4*c, 8*c, use_bn, use_dropout, dropout_rate, activation)

        self.block5 = nn.Sequential(
            nn.Conv2d(8*c, 8*c, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(8*c) if use_bn else nn.Identity(),
            get_activation(activation),
            nn.Conv2d(8*c, 8*c, kernel_size=3, padding=1),
            nn.BatchNorm2d(8*c) if use_bn else nn.Identity(),
            get_activation(activation),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout(dropout_rate) if use_dropout else nn.Identity(),
        )

        # 分类层
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(8*c * 1 * 1, 512),
            get_activation(activation),
            nn.Dropout(dropout_rate) if use_dropout else nn.Identity(),
            nn.Linear(512, num_classes),
        )

        self.apply(init_weights_)

    @staticmethod
    def _make_block(in_channels, out_channels, use_bn, use_dropout, dropout_rate, activation):
        """一个卷积块: Conv→BN→Act → Conv→BN→Act → Pool → Dropout"""
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(out_channels) if use_bn else nn.Identity(),
            get_activation(activation),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels) if use_bn else nn.Identity(),
            get_activation(activation),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout(dropout_rate) if use_dropout else nn.Identity(),
        )

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)
        x = self.classifier(x)
        return x

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == "__main__":
    for act in ['relu', 'leakyrelu', 'gelu', 'silu']:
        model = MyCNN(base_channels=64, activation=act)
        print(f"activation={act}: {model.count_parameters():,} parameters")
