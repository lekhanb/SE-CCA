import os
import time
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import timm
from sklearn.metrics import balanced_accuracy_score

CACHE_DIR = r"C:\skin_cache_384"
IMG_SIZE = 288      # Fits comfortably in 8GB RTX 5050 VRAM (no system RAM spillover)
BATCH_SIZE = 16     # Keeps peak VRAM under 4.2 GB
EPOCHS = 22
LR = 1.5e-4

class SkinLesionDataset(Dataset):
    def __init__(self, df, class_to_idx, transform=None):
        self.paths = df['image_path'].values
        self.labels = [class_to_idx[d] for d in df['diagnosis'].values]
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        with Image.open(self.paths[idx]) as img:
            img = self.transform(img)
        return img, self.labels[idx]

class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, label_smoothing=0.05):
        super().__init__()
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, logits, targets):
        ce_loss = F.cross_entropy(logits, targets, reduction='none', label_smoothing=self.label_smoothing)
        pt = torch.exp(-ce_loss)
        return (((1 - pt) ** self.gamma) * ce_loss).mean()

if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    torch.backends.cudnn.benchmark = True

    train_df = pd.read_csv(os.path.join(CACHE_DIR, 'train_labels.csv'))
    val_df = pd.read_csv(os.path.join(CACHE_DIR, 'val_labels.csv'))

    CLASSES = sorted(train_df['diagnosis'].unique())
    class_to_idx = {c: i for i, c in enumerate(CLASSES)}

    IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def gpu_preprocess_batch(images_tensor, is_train=False, power=6):
        # Fast GPU-side geometric augmentations (0 CPU overhead)
        if is_train:
            if torch.rand(1).item() < 0.5:
                images_tensor = torch.flip(images_tensor, dims=[3])
            if torch.rand(1).item() < 0.5:
                images_tensor = torch.flip(images_tensor, dims=[2])
            k = int(torch.randint(0, 4, (1,)).item())
            if k > 0:
                images_tensor = torch.rot90(images_tensor, k, dims=[2, 3])

        # Shades-of-Gray Color Constancy on GPU
        img_255 = images_tensor * 255.0
        rgb_vec = img_255.pow(power).mean(dim=(2, 3), keepdim=True).pow(1.0 / power)
        rgb_norm = rgb_vec.pow(2.0).sum(dim=1, keepdim=True).sqrt()
        rgb_vec = rgb_vec / (rgb_norm + 1e-6)
        scale = 1.0 / (rgb_vec * np.sqrt(3.0) + 1e-6)
        corrected = torch.clamp(img_255 * scale, 0.0, 255.0) / 255.0
        return (corrected - IMAGENET_MEAN) / IMAGENET_STD

    # Minimal CPU work: fast resize + ToTensor
    base_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
    ])

    train_loader = DataLoader(
        SkinLesionDataset(train_df, class_to_idx, base_transform),
        batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True, persistent_workers=True
    )
    val_loader = DataLoader(
        SkinLesionDataset(val_df, class_to_idx, base_transform),
        batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True, persistent_workers=True
    )

    model = timm.create_model('convnext_small.fb_in22k_ft_in1k_384', pretrained=True, num_classes=len(CLASSES), drop_rate=0.4)
    model.to(device)

    criterion = FocalLoss(gamma=2.0, label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)
    scaler = torch.amp.GradScaler('cuda')

    os.makedirs('models', exist_ok=True)
    best_val_acc = 0.0
    total_batches = len(train_loader)

    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        model.train()
        correct, total = 0, 0

        for step, (images, labels) in enumerate(train_loader, 1):
            images = gpu_preprocess_batch(images.to(device, non_blocking=True), is_train=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda'):
                outputs = model(images)
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)

            if step % 100 == 0 or step == total_batches:
                vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
                print(f"  Epoch {epoch:02d} [{step}/{total_batches}] - {time.time() - t0:.1f}s | Peak VRAM: {vram_gb:.2f} GB", end="\r")

        scheduler.step()
        train_acc = correct / total

        model.eval()
        val_preds, val_targets = [], []
        with torch.no_grad():
            for images, labels in val_loader:
                images = gpu_preprocess_batch(images.to(device, non_blocking=True), is_train=False)
                with torch.amp.autocast('cuda'):
                    outputs = model(images)
                val_preds.extend(outputs.argmax(1).cpu().numpy())
                val_targets.extend(labels.numpy())

        val_acc = np.mean(np.array(val_preds) == np.array(val_targets))
        bal_acc = balanced_accuracy_score(val_targets, val_preds)
        elapsed = time.time() - t0

        print(f"Epoch {epoch:02d}/{EPOCHS} [{elapsed:.1f}s] - Train Acc: {train_acc*100:.2f}% | Val Acc: {val_acc*100:.2f}% | Bal Acc: {bal_acc*100:.2f}%          ")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({'model_state': model.state_dict(), 'classes': CLASSES, 'img_size': IMG_SIZE}, 'models/best_convnext384_pt.pth')
            print(f"  --> Saved new best model (Val Acc: {best_val_acc*100:.2f}%)")