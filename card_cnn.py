import torch
import torch.nn as nn
import torch.nn.functional as F

class cblock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel=3, stride=1, padding=1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel, stride=stride, padding=padding, bias=False)
        self.bn   = nn.BatchNorm2d(out_ch)

    def forward(self, x):
        return F.relu(self.bn(self.conv(x)), inplace=True)

class rblock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.cb1 = cblock(channels, channels)
        self.cb2 = cblock(channels, channels)

    def forward(self, x):
        return F.relu(self.cb2(self.cb1(x)) + x, inplace=True)

class CardClassifierCNN(nn.Module):
    NUM_CLASSES = 53

    def __init__(self, num_classes: int = NUM_CLASSES, dropout: float = 0.4):
        super().__init__()

        self.stem = nn.Sequential(cblock(3,  32, kernel=3, stride=2, padding=1),cblock(32, 64, kernel=3, stride=2, padding=1),)
        self.stage1 = nn.Sequential(cblock(64, 128, stride=2),rblock(128),rblock(128),)
        self.stage2 = nn.Sequential(cblock(128, 256, stride=2),rblock(256),rblock(256),)
        self.stage3 = nn.Sequential(cblock(256, 512, stride=2),rblock(512),rblock(512),)

        self.pool    = nn.AdaptiveAvgPool2d(1)      
        self.dropout = nn.Dropout(dropout)
        self.fc1     = nn.Linear(512, 256)
        self.fc2     = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.pool(x).flatten(1)
        x = self.dropout(F.relu(self.fc1(x), inplace=True))
        return self.fc2(x)

if __name__ == "__main__":
    model = CardClassifierCNN()
    dummy = torch.zeros(4, 3, 128, 128)
    out   = model(dummy)
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Output shape : {out.shape}")      
    print(f"Trainable params: {total:,}")