import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# Use the dataset inside your project folder
DATASET_PATH = r"C:\Users\jyoth\PycharmProjects\PotatoDiseaseDetection\dataset"

# Image transformations
transform_train = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(20),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5],
                         std=[0.5, 0.5, 0.5])
])

transform_val_test = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5],
                         std=[0.5, 0.5, 0.5])
])

# Load datasets
train_dataset = datasets.ImageFolder(root=fr"{DATASET_PATH}\train", transform=transform_train)
val_dataset   = datasets.ImageFolder(root=fr"{DATASET_PATH}\val", transform=transform_val_test)
test_dataset  = datasets.ImageFolder(root=fr"{DATASET_PATH}\test", transform=transform_val_test)

# Data loaders
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader   = DataLoader(val_dataset, batch_size=32, shuffle=False)
test_loader  = DataLoader(test_dataset, batch_size=32, shuffle=False)

# Check classes
print("Classes:", train_dataset.classes)
print(f"Train samples: {len(train_dataset)}")
print(f"Val samples: {len(val_dataset)}")
print(f"Test samples: {len(test_dataset)}")
