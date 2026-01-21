import os, shutil
from sklearn.model_selection import train_test_split

# Paths
base_dir = "PlantVillage"
output_dir = "dataset"


# Create output folders
for split in ["train", "val", "test"]:
    for category in ["Potato___Early_blight", "Potato___Late_blight", "Potato___healthy"]:
        os.makedirs(os.path.join(output_dir, split, category), exist_ok=True)

# Function to split data
def split_data(category):
    src_dir = os.path.join(base_dir, category)
    images = os.listdir(src_dir)

    train_files, temp_files = train_test_split(images, test_size=0.3, random_state=42)
    val_files, test_files = train_test_split(temp_files, test_size=0.33, random_state=42)

    for file in train_files:
        shutil.copy(os.path.join(src_dir, file), os.path.join(output_dir, "train", category))
    for file in val_files:
        shutil.copy(os.path.join(src_dir, file), os.path.join(output_dir, "val", category))
    for file in test_files:
        shutil.copy(os.path.join(src_dir, file), os.path.join(output_dir, "test", category))

# Apply to all categories
for category in ["Potato___Early_blight", "Potato___Late_blight", "Potato___healthy"]:
    split_data(category)

print("Dataset successfully split into train/val/test.")
