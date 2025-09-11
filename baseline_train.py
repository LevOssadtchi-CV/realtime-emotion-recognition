import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm
import os
import torch.nn.functional as F
from model import EmotionCNN


# --- Параметры ---
data_dir = "emo"
batch_size = 64   # уменьшили, чтобы быстрее
epochs = 10       # меньше эпох для теста
learning_rate = 1e-3
img_size = 128

# --- Трансформации ---
train_transforms = transforms.Compose([
    transforms.Resize((img_size, img_size)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize([0.5,0.5,0.5],[0.5,0.5,0.5])
])

val_transforms = transforms.Compose([
    transforms.Resize((img_size, img_size)),
    transforms.ToTensor(),
    transforms.Normalize([0.5,0.5,0.5],[0.5,0.5,0.5])
])

# --- Датасеты ---
full_train_dataset = datasets.ImageFolder(os.path.join(data_dir,'train'), transform=train_transforms)
val_dataset = datasets.ImageFolder(os.path.join(data_dir,'test'), transform=val_transforms)

val_size = int(0.1 * len(full_train_dataset))
train_size = len(full_train_dataset) - val_size
train_dataset, val_dataset_extra = random_split(full_train_dataset, [train_size, val_size])
val_dataset_extra.dataset.transform = val_transforms

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset_extra, batch_size=batch_size, shuffle=False)

# --- Модель, loss, optimizer ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = EmotionCNN(num_classes=7).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

best_val_acc = 0.0  # для отслеживания лучшей модели

# --- Цикл обучения ---
for epoch in range(1, epochs+1):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in tqdm(train_loader):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
    
    train_loss = running_loss / total
    train_acc = correct / total

    model.eval()
    val_loss = 0.0
    val_correct = 0
    val_total = 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            val_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            val_total += labels.size(0)
            val_correct += predicted.eq(labels).sum().item()
    val_loss /= val_total
    val_acc = val_correct / val_total

    print(f"Epoch {epoch}/{epochs}: Train Loss {train_loss:.4f}, Train Acc {train_acc:.4f}, "
          f"Val Loss {val_loss:.4f}, Val Acc {val_acc:.4f}")

    # --- Сохраняем модель после каждой эпохи ---
    os.makedirs("checkpoints", exist_ok=True)
    torch.save(model.state_dict(), f"checkpoints/emotion_epoch_{epoch}.pth")

    # --- Сохраняем лучшую модель по валидационной точности ---
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), "checkpoints/emotion_best.pth")
        print(f"Лучшая модель обновлена! Val Acc: {best_val_acc:.4f}")
