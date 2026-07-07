import os
import copy
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from card_cnn import CardClassifierCNN

DATA_ROOT  = "datasets/poker_data"                                      
IMG_SIZE   = 128
BATCH      = 128
EPOCHS     = 40
LR         = 1e-3
WEIGHT_DECAY = 1e-4
SAVE_PATH  = "best_card_cnn.pth"
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Training on: {DEVICE}")

traintrans = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(20),
    transforms.ColorJitter(brightness=0.4, contrast=0.4,
                           saturation=0.3, hue=0.05),
    transforms.RandomPerspective(distortion_scale=0.3, p=0.5),
    transforms.RandomGrayscale(p=0.05), 
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])

valtrans = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])

traindatas = datasets.ImageFolder(os.path.join(DATA_ROOT, "train"), transform=traintrans)
valdatas   = datasets.ImageFolder(os.path.join(DATA_ROOT, "val"),   transform=valtrans)

trainload = DataLoader(traindatas, batch_size=BATCH, shuffle=True,
                      num_workers=0, pin_memory=True)
valload   = DataLoader(valdatas,   batch_size=BATCH, shuffle=False,
                      num_workers=0, pin_memory=True)

print(f"Train samples: {len(traindatas)} | Val samples: {len(valdatas)}")
print(f"Classes: {traindatas.classes}")

model     = CardClassifierCNN(num_classes=len(traindatas.classes)).to(DEVICE)
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
bestvac = 0.0
bestweight = copy.deepcopy(model.state_dict())

for epoch in range(1, EPOCHS + 1):
    model.train()
    trainloss, traincor = 0.0, 0
    for imgs, labels in trainload:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        logits = model(imgs)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        trainloss    += loss.item() * imgs.size(0)
        traincor += (logits.argmax(1) == labels).sum().item()

    model.eval()
    valloss, valcor = 0.0, 0
    with torch.no_grad():
        for imgs, labels in valload:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            logits = model(imgs)
            valloss    += criterion(logits, labels).item() * imgs.size(0)
            valcor += (logits.argmax(1) == labels).sum().item()

    scheduler.step()

    tacc = traincor / len(traindatas) * 100
    vacc = valcor   / len(valdatas)   * 100

    print(f"Epoch {epoch:02d}/{EPOCHS}  "
          f"Train Loss: {trainloss/len(traindatas):.4f}  Acc: {tacc:.1f}%  |  "
          f"Val Loss: {valloss/len(valdatas):.4f}  Acc: {vacc:.1f}%")

    if vacc > bestvac:
        bestvac = vacc
        bestweight = copy.deepcopy(model.state_dict())
        torch.save(bestweight, SAVE_PATH)
        print(f"  ✓ Saved new best model  (val acc = {vacc:.1f}%)")

print(f"\nTraining complete. Best val accuracy: {bestvac:.1f}%")
print(f"Weights saved to: {SAVE_PATH}")

import json
with open("class_to_idx.json", "w") as f:
    json.dump(traindatas.class_to_idx, f, indent=2)
print("Class mapping saved to class_to_idx.json")