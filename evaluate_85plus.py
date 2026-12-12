import os
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import timm
from sklearn.metrics import classification_report, balanced_accuracy_score

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CACHE_DIR = r"C:\skin_cache_384"
BATCH_SIZE = 16

checkpoint = torch.load('models/best_convnext384_pt.pth', map_location=device, weights_only=False)
CLASSES = checkpoint['classes']
IMG_SIZE = checkpoint.get('img_size', 288)
class_to_idx = {c: i for i, c in enumerate(CLASSES)}

model = timm.create_model('convnext_small.fb_in22k_ft_in1k_384', pretrained=False, num_classes=len(CLASSES))
model.load_state_dict(checkpoint['model_state'])
model.to(device)
model.eval()

def color_constancy(pil_img, power=6):
    img = np.asarray(pil_img, dtype=np.float32)
    img_power = np.power(img, power)
    rgb_vec = np.power(np.mean(img_power, axis=(0, 1)), 1.0 / power)
    rgb_norm = np.sqrt(np.sum(np.power(rgb_vec, 2.0)))
    rgb_vec = rgb_vec / (rgb_norm + 1e-6)
    rgb_vec = 1.0 / (rgb_vec * np.sqrt(3.0) + 1e-6)
    img = np.clip(img * rgb_vec, 0, 255).astype(np.uint8)
    return Image.fromarray(img)

base_norm = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

class TTATestDataset(Dataset):
    def __init__(self, df):
        self.paths = df['image_path'].values
        self.labels = [class_to_idx[d] for d in df['diagnosis'].values]

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        img = color_constancy(img)
        img = ImageOps.fit(img, (IMG_SIZE, IMG_SIZE), method=Image.Resampling.BILINEAR)

        views = [
            img,
            ImageOps.mirror(img),
            ImageOps.flip(img),
            img.rotate(90),
            img.rotate(180),
            img.rotate(270),
        ]
        stacked = torch.stack([base_norm(v) for v in views], dim=0)
        return stacked, self.labels[idx]

test_csv = os.path.join(CACHE_DIR, 'test_labels.csv') if os.path.exists(os.path.join(CACHE_DIR, 'test_labels.csv')) else os.path.join('reports', 'test_labels.csv')
test_df = pd.read_csv(test_csv)
test_loader = DataLoader(TTATestDataset(test_df), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

all_preds, all_targets = [], []
with torch.no_grad():
    for views_batch, labels in test_loader:
        B, V, C, H, W = views_batch.shape
        flat_views = views_batch.view(B * V, C, H, W).to(device)
        with torch.amp.autocast('cuda'):
            logits = model(flat_views)
            probs = F.softmax(logits, dim=-1).view(B, V, -1).mean(dim=1)
        all_preds.extend(probs.argmax(dim=1).cpu().numpy())
        all_targets.extend(labels.numpy())

y_pred = np.array(all_preds)
y_true = np.array(all_targets)

print(f"\n6-View TTA Overall Test Accuracy:  {np.mean(y_pred == y_true) * 100:.2f}%")
print(f"6-View TTA Balanced Test Accuracy: {balanced_accuracy_score(y_true, y_pred) * 100:.2f}%\n")
print(classification_report(y_true, y_pred, target_names=CLASSES, digits=4))