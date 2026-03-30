import os
from pathlib import Path
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
from torchvision import models

# ---------------- CONFIG ----------------
dataset_root = r"C:\Users\Tanusree\Downloads\Descripting\PROJECT-2\Project-2 code\organized folder of dataset"
train_img_dir = os.path.join(dataset_root, "train", "images")
train_label_dir = os.path.join(dataset_root, "train", "labels")
val_img_dir   = os.path.join(dataset_root, "val", "images")
val_label_dir = os.path.join(dataset_root, "val", "labels")
work_dir = r"C:\Users\Tanusree\Downloads\Descripting\PROJECT-2\Project-2 code\dbnet_trained"
os.makedirs(work_dir, exist_ok=True)

batch_size = 2
lr = 1e-3
epochs = 50
device = "cuda" if torch.cuda.is_available() else "cpu"
img_size = (640, 640)  # height, width
# ----------------------------------------

# ---------------- DATASET ----------------
class DBNetDataset(Dataset):
    def __init__(self, img_dir, label_dir, img_size=(640,640)):
        self.img_dir = Path(img_dir)
        self.label_dir = Path(label_dir)
        self.img_files = [f for f in self.img_dir.rglob("*.*") if f.suffix.lower() in [".png",".jpg",".jpeg",".bmp"]]
        self.img_size = img_size

    def __len__(self):
        return len(self.img_files)

    def __getitem__(self, idx):
        img_path = self.img_files[idx]
        img = cv2.imread(str(img_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        mask = np.zeros(img.shape[:2], dtype=np.uint8)
        label_file = self.label_dir / (img_path.stem + ".txt")
        if label_file.exists():
            with open(label_file, "r", encoding="utf-8") as f:
                for line in f:
                    coords = list(map(int, line.strip().split(",")[:-1]))
                    pts = np.array(coords).reshape(-1,2)
                    cv2.fillPoly(mask, [pts], 255)

        # Resize both image and mask to fixed size
        img = cv2.resize(img, (self.img_size[1], self.img_size[0]))
        mask = cv2.resize(mask, (self.img_size[1], self.img_size[0]), interpolation=cv2.INTER_NEAREST)

        img = torch.from_numpy(img).permute(2,0,1).float()/255.0
        mask = torch.from_numpy(mask).unsqueeze(0).float()/255.0
        return img, mask

train_dataset = DBNetDataset(train_img_dir, train_label_dir, img_size)
val_dataset   = DBNetDataset(val_img_dir, val_label_dir, img_size)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader   = DataLoader(val_dataset, batch_size=1)

# ---------------- MODEL ----------------
class DBNet(nn.Module):
    def __init__(self, pretrained=True):
        super(DBNet, self).__init__()
        resnet = models.resnet18(pretrained=pretrained)
        self.encoder = nn.Sequential(*list(resnet.children())[:-2])
        self.fpn = nn.Conv2d(512, 256, kernel_size=1)
        self.head = nn.Conv2d(256, 1, kernel_size=1)

    def forward(self, x):
        x = self.encoder(x)
        x = self.fpn(x)
        x = F.interpolate(x, scale_factor=32, mode="bilinear", align_corners=False)
        x = self.head(x)
        return torch.sigmoid(x)

# ---------------- LOSS ----------------
class DiceLoss(nn.Module):
    def __init__(self, eps=1e-6):
        super(DiceLoss, self).__init__()
        self.eps = eps
    def forward(self, preds, targets):
        preds = preds.view(-1)
        targets = targets.view(-1)
        intersection = (preds * targets).sum()
        return 1 - (2 * intersection + self.eps) / (preds.sum() + targets.sum() + self.eps)

class BCEDiceLoss(nn.Module):
    def __init__(self):
        super(BCEDiceLoss, self).__init__()
        self.bce = nn.BCELoss()
        self.dice = DiceLoss()
    def forward(self, preds, targets):
        return self.bce(preds, targets) + self.dice(preds, targets)

# ---------------- TRAINING ----------------
best_loss = float('inf')
model = DBNet().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=lr)
criterion = BCEDiceLoss()

print("Starting training...")
for epoch in range(epochs):
    model.train()
    total_loss = 0
    for batch_idx, (imgs, masks) in enumerate(train_loader):
        imgs, masks = imgs.to(device), masks.to(device)
        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, masks)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        
        # Print progress
        if batch_idx % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs} | Batch {batch_idx}/{len(train_loader)} | Loss: {loss.item():.4f}")
    
    avg_loss = total_loss / len(train_loader)
    print(f"Epoch {epoch+1}/{epochs}, Train Loss: {avg_loss:.4f}")
    
    # Save only if we get a better model
    if avg_loss < best_loss:
        best_loss = avg_loss
        print(f"Saving best model with loss: {best_loss:.4f}")
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': best_loss,
        }, os.path.join(work_dir, 'dbnet_best_model.pth'))

print(f"✅ Training completed. Best model saved to {work_dir}/dbnet_best_model.pth")

# Loading the saved model
checkpoint = torch.load(os.path.join(work_dir, 'dbnet_best_model.pth'))
model = DBNet().to(device)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()  # Set to evaluation mode


