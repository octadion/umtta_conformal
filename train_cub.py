import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
from tqdm import tqdm
import time

print("="*70)
print("CUB-BIRDS TRAINING (Progressive Unfreezing Strategy)")
print("="*70)


CONFIG = {
    'batch_size': 32,
    'num_workers': 4,
    'num_classes': 200,
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',

    # Progressive training stages
    'stage1_epochs': 5,   # Warmup FC only
    'stage2_epochs': 10,  # + layer4
    'stage3_epochs': 15,  # + layer3

    'stage1_lr': 0.001,
    'stage2_lr': 0.0005,
    'stage3_lr': 0.0001,

    'weight_decay': 5e-4,
}

print("\nTraining Configuration:")
for k, v in CONFIG.items():
    print(f"  {k}: {v}")

if torch.cuda.is_available():
    print(f"\nGPU: {torch.cuda.get_device_name(0)}")
else:
    print("\nNo GPU detected!")


train_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.RandomCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3),
    transforms.RandomRotation(15),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

test_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])


train_dataset = torchvision.datasets.ImageFolder(
    'CUB_organized/train',
    transform=train_transform
)

test_dataset = torchvision.datasets.ImageFolder(
    'CUB_organized/test',
    transform=test_transform
)

train_loader = DataLoader(
    train_dataset,
    batch_size=CONFIG['batch_size'],
    shuffle=True,
    num_workers=CONFIG['num_workers'],
    pin_memory=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=CONFIG['batch_size'],
    shuffle=False,
    num_workers=CONFIG['num_workers'],
    pin_memory=True
)

print(f"\nDatasets loaded:")
print(f"  Train: {len(train_dataset)} images")
print(f"  Test: {len(test_dataset)} images")


def setup_model_for_stage(model, stage):
    if stage == 1:
        for name, param in model.named_parameters():
            param.requires_grad = ('fc' in name)
        print("Stage 1: Training FC only")
    elif stage == 2:
        for name, param in model.named_parameters():
            param.requires_grad = ('layer4' in name or 'fc' in name)
        print("Stage 2: Training layer4 + FC")
    elif stage == 3:
        for name, param in model.named_parameters():
            param.requires_grad = ('layer3' in name or 'layer4' in name or 'fc' in name)
        print("Stage 3: Training layer3 + layer4 + FC")

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"   Trainable: {trainable:,} / {total:,} ({100*trainable/total:.1f}%)")
    return model

model = torchvision.models.resnet50(pretrained=True)
model.fc = nn.Linear(2048, CONFIG['num_classes'])
model = model.to(CONFIG['device'])

criterion = nn.CrossEntropyLoss()

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(loader, desc='Training')
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        pbar.set_postfix({
            'loss': f'{running_loss/(pbar.n+1):.3f}',
            'acc': f'{100.*correct/total:.2f}%'
        })

    return running_loss / len(loader), 100. * correct / total


def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in tqdm(loader, desc='Evaluating'):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    return running_loss / len(loader), 100. * correct / total

best_acc = 0.0
best_epoch = 0
total_start_time = time.time()

# STAGE 1
print(f"\n{'='*70}")
print("STAGE 1: WARMUP FC LAYER (5 epochs)")
print(f"{'='*70}\n")

model = setup_model_for_stage(model, stage=1)
optimizer = optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=CONFIG['stage1_lr'], weight_decay=CONFIG['weight_decay']
)

for epoch in range(1, CONFIG['stage1_epochs'] + 1):
    print(f"\n[Stage 1] Epoch {epoch}/{CONFIG['stage1_epochs']}")
    train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, CONFIG['device'])
    test_loss, test_acc = evaluate(model, test_loader, criterion, CONFIG['device'])
    print(f"  Train: {train_acc:.2f}% | Test: {test_acc:.2f}%")
    if test_acc > best_acc:
        best_acc = test_acc
        best_epoch = epoch

# STAGE 2
print(f"\n{'='*70}")
print("STAGE 2: UNFREEZE LAYER4 (10 epochs)")
print(f"{'='*70}\n")

model = setup_model_for_stage(model, stage=2)
optimizer = optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=CONFIG['stage2_lr'], weight_decay=CONFIG['weight_decay']
)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3)

for epoch in range(1, CONFIG['stage2_epochs'] + 1):
    print(f"\n[Stage 2] Epoch {epoch}/{CONFIG['stage2_epochs']}")
    train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, CONFIG['device'])
    test_loss, test_acc = evaluate(model, test_loader, criterion, CONFIG['device'])
    scheduler.step(test_acc)
    print(f"  Train: {train_acc:.2f}% | Test: {test_acc:.2f}%")
    if test_acc > best_acc:
        best_acc = test_acc
        best_epoch = epoch
        torch.save({'model_state_dict': model.state_dict(), 'best_acc': best_acc}, 'resnet50_cub_best.pth')
        print(f"  ✅ New best: {best_acc:.2f}%")

# STAGE 3
print(f"\n{'='*70}")
print("STAGE 3: UNFREEZE LAYER3 (15 epochs)")
print(f"{'='*70}\n")

model = setup_model_for_stage(model, stage=3)
optimizer = optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=CONFIG['stage3_lr'], weight_decay=CONFIG['weight_decay']
)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3)

for epoch in range(1, CONFIG['stage3_epochs'] + 1):
    print(f"\n[Stage 3] Epoch {epoch}/{CONFIG['stage3_epochs']}")
    train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, CONFIG['device'])
    test_loss, test_acc = evaluate(model, test_loader, criterion, CONFIG['device'])
    scheduler.step(test_acc)
    print(f"  Train: {train_acc:.2f}% | Test: {test_acc:.2f}%")
    if test_acc > best_acc:
        best_acc = test_acc
        best_epoch = epoch
        torch.save({'model_state_dict': model.state_dict(), 'best_acc': best_acc}, 'resnet50_cub_best.pth')
        print(f"  New best: {best_acc:.2f}%")
    if test_acc >= 79.0 and test_acc <= 82.0:
        print(f"\nTarget range reached! ({test_acc:.2f}%)")
        break

# FINAL
total_elapsed = time.time() - total_start_time
print(f"\n{'='*70}")
print(f"TRAINING COMPLETED in {total_elapsed/60:.2f} minutes")
print(f"Best accuracy: {best_acc:.2f}%")
print(f"{'='*70}")

checkpoint = torch.load('resnet50_cub_best.pth')
model.load_state_dict(checkpoint['model_state_dict'])
torch.save(model.state_dict(), 'resnet50_cub.pth')
print(f"\nModel saved as 'resnet50_cub.pth'")
