import os
import torch
from torchvision import transforms
from PIL import Image
from model import PotatoCNN  # Make sure this file contains your CNN class

# ------------------ Device Setup ------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ------------------ Load Model ------------------
model_path = os.path.join(os.getcwd(), "models", "potato_cnn.pth")
if not os.path.exists(model_path):
    raise FileNotFoundError(f"Model file not found: {model_path}")

model = PotatoCNN(num_classes=3).to(device)
model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()  # evaluation mode

# ------------------ Class Names ------------------
classes = ['Potato___Early_blight', 'Potato___Late_blight', 'Potato___healthy']


# ------------------ Prediction Function ------------------
def predict(image_path):
    try:
        # Transform image
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
        ])

        # Open image
        image = Image.open(image_path).convert('RGB')
        image = transform(image).unsqueeze(0).to(device)  # add batch dimension

        # Prediction
        with torch.no_grad():
            output = model(image)
            _, predicted = torch.max(output, 1)

        # Print result
        print(f"{os.path.basename(image_path)} --> Predicted Class: {classes[predicted.item()]}")

    except Exception as e:
        print(f"Error processing {image_path}: {e}")


# ------------------ Folder with Test Images ------------------
test_folder = r"C:\Users\jyoth\PycharmProjects\PotatoDiseaseDetection\dataset\test\Potato___Late_blight"

# ------------------ Predict All Images in Folder ------------------
for filename in os.listdir(test_folder):
    if filename.lower().endswith((".jpg", ".jpeg", ".png")):
        image_path = os.path.join(test_folder, filename)
        predict(image_path)
