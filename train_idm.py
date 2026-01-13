import os
import glob
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import random

# Configuration
DATA_DIR = "dataset_v1_fast"    # Preprocessed dataset folder.
CHECKPOINT_DIR = "checkpoints"
BATCH_SIZE = 64
LEARNING_RATE = 1e-4
EPOCHS = 10
NUM_WORKERS = 4  # .npy loads are fast; 4 workers are enough
SEED = 42

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

class GD_Fast_Dataset(Dataset):
    def __init__(self, file_list):
        self.files_img = file_list
        # Build matching action file paths.
        self.files_act = [f.replace("_imgs.npy", "_acts.npy") for f in file_list]
        self.index_map = []
        
        print("Scanning dataset index...")
        for i, f in enumerate(self.files_act):
            try:
                # NPY header reads are fast.
                actions = np.load(f, mmap_mode='r')
                n_frames = len(actions)
                if n_frames > 1:
                    self.index_map.append((i, n_frames - 1))
            except Exception as e:
                print(f"Warning: failed to read action file {f}: {e}")
                
        self.flat_indices = []
        for file_idx, count in self.index_map:
            for frame_idx in range(count):
                self.flat_indices.append((file_idx, frame_idx))

    def __len__(self):
        return len(self.flat_indices)

    def __getitem__(self, idx):
        file_idx, frame_idx = self.flat_indices[idx]
        
        f_img = self.files_img[file_idx]
        f_act = self.files_act[file_idx]
        
        # Use mmap to avoid loading whole files into memory.
        imgs_mmap = np.load(f_img, mmap_mode='r')
        acts_mmap = np.load(f_act, mmap_mode='r')
        
        # Frames are RGB 128x128; copy into writable arrays.
        img_t = imgs_mmap[frame_idx].copy()
        img_next = imgs_mmap[frame_idx + 1].copy()
        action = acts_mmap[frame_idx].copy()
        
        # Stack and convert to tensor.
        img_stack = np.concatenate([img_t, img_next], axis=-1)
        # (H, W, C) -> (C, H, W)
        img_tensor = torch.from_numpy(img_stack).permute(2, 0, 1).float() / 255.0
        
        return img_tensor, torch.tensor(action, dtype=torch.float32)

# Model definition.
class VisualIDM(nn.Module):
    def __init__(self):
        super(VisualIDM, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(6, 32, 5, 2, 2), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 64, 3, 2, 1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 128, 3, 2, 1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.Conv2d(128, 256, 3, 2, 1), nn.BatchNorm2d(256), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 1)
        )

    def forward(self, x):
        return self.head(self.features(x))


def main():
    if not os.path.exists(CHECKPOINT_DIR): os.makedirs(CHECKPOINT_DIR)
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")

    # Find all *_imgs.npy files.
    all_files = sorted(glob.glob(os.path.join(DATA_DIR, "*_imgs.npy")))
    random.shuffle(all_files)
    
    split_idx = int(0.9 * len(all_files))
    train_files = all_files[:split_idx]
    val_files = all_files[split_idx:]
    
    train_dataset = GD_Fast_Dataset(train_files)
    val_dataset = GD_Fast_Dataset(val_files)

    if len(train_dataset) == 0:
        print("Training set is empty. Exiting.")
        return
    
    # Data loader tuning.
    train_loader_kwargs = dict(
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )
    if NUM_WORKERS > 0:
        train_loader_kwargs.update(persistent_workers=True, prefetch_factor=2)
    train_loader = DataLoader(train_dataset, **train_loader_kwargs)
    
    val_loader = None
    if len(val_dataset) > 0:
        val_loader_kwargs = dict(
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=NUM_WORKERS,
            pin_memory=True,
        )
        if NUM_WORKERS > 0:
            val_loader_kwargs.update(persistent_workers=True, prefetch_factor=2)
        val_loader = DataLoader(val_dataset, **val_loader_kwargs)

    model = VisualIDM().to(device)
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.BCEWithLogitsLoss()

    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)  # Optional mixed-precision speedup.

    print(f"Starting fast training | Device: {device} | Backend: Resized NPY")
    
    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")
        
        for imgs, labels in loop:
            # Non-blocking transfer.
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True).unsqueeze(1)
            
            with torch.cuda.amp.autocast(enabled=use_amp):  # Mixed precision.
                outputs = model(imgs)
                loss = criterion(outputs, labels)
            
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            train_loss += loss.item()
            loop.set_postfix(loss=loss.item())
            
        avg_train_loss = train_loss / len(train_loader)

        val_acc_str = "N/A"
        avg_val_loss = 0.0
        if val_loader:
            model.eval()
            val_loss_sum = 0.0
            correct = 0
            total = 0
            with torch.no_grad():
                for imgs, labels in val_loader:
                    imgs = imgs.to(device, non_blocking=True)
                    labels = labels.to(device, non_blocking=True).unsqueeze(1)
                    outputs = model(imgs)
                    loss = criterion(outputs, labels)
                    val_loss_sum += loss.item()

                    probs = torch.sigmoid(outputs)
                    preds = (probs > 0.5).float()
                    correct += (preds == labels).sum().item()
                    total += labels.size(0)

            if total > 0:
                avg_val_loss = val_loss_sum / len(val_loader)
                val_acc_str = f"{correct / total:.2%}"

        print(f"Epoch {epoch+1}: Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Val Acc: {val_acc_str}")
        torch.save(model.state_dict(), os.path.join(CHECKPOINT_DIR, f"idm_epoch_{epoch+1}.pth"))

if __name__ == "__main__":
    main()
    
    
