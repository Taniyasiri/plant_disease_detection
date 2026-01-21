import streamlit as st
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
from model import PotatoCNN  # make sure model.py is in same folder

# Load model
model = PotatoCNN(num_classes=3)
model.load_state_dict(torch.load("models/potato_model.pth", map_location=torch.device("cpu")))
model.eval()

# Class labels (update if needed)
class_names = ["Early Blight", "Late Blight", "Healthy"]

# Image preprocessing (must match training!)
transform = transforms.Compose([
    transforms.Resize((128, 128)),   # use your training size
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])  # adjust if different
])

st.title("🥔 Potato Disease Detection")
st.write("Upload one or more potato leaf images to detect disease.")

# ✅ Single uploader that accepts multiple files
uploaded_files = st.file_uploader(
    "Choose image(s)...",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=True
)

if uploaded_files:
    for uploaded_file in uploaded_files:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption=f"Uploaded: {uploaded_file.name}", use_container_width=True)

        # Preprocess
        img_tensor = transform(image).unsqueeze(0)  # shape (1, C, H, W)

        # Prediction
        with torch.no_grad():
            outputs = model(img_tensor)
            probs = F.softmax(outputs, dim=1)
            conf, pred = torch.max(probs, 1)

        disease = class_names[pred.item()]
        accuracy = conf.item() * 100

        st.subheader(f"Prediction: {disease}")
        st.write(f"Confidence: {accuracy:.2f}%")
        st.markdown("---")  # separator line between results
