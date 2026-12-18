
import streamlit as st
import torch
import torch.nn as nn

from PIL import Image
from torchvision import transforms
from torchvision.models import mobilenet_v2

# 1. Page configuration
st.set_page_config(
    page_title="AI Image Detector",
    page_icon="🔍",
    layout="centered"
)

st.title("AI Image Detection System")
st.write("Upload an image to analyze whether it is AI-generated or real.")

# 2. Device
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# 3. Load trained model
@st.cache_resource
def load_model():

    checkpoint = torch.load(
        "models/ai_image_detector.pth",
        map_location=DEVICE
    )

    classes = checkpoint["classes"]

    model = mobilenet_v2(weights=None)

    input_features = model.classifier[1].in_features

    model.classifier[1] = nn.Linear(
        input_features,
        len(classes)
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    model = model.to(DEVICE)
    model.eval()

    return model, classes


model, classes = load_model()

# 4. Image transformation
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# 5. Upload image
uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Image",
        use_container_width=True
    )

    # 6. Analyze image
    if st.button("Analyze Image"):

        with st.spinner("Analyzing image..."):

            input_image = transform(image).unsqueeze(0)
            input_image = input_image.to(DEVICE)

            with torch.no_grad():

                outputs = model(input_image)

                scores = torch.softmax(outputs, dim=1)

                predicted_index = torch.argmax(scores, dim=1).item()

                prediction = classes[predicted_index]

                score = scores[0][predicted_index].item() * 100

        # 7. Display result
        st.subheader("Analysis Result")

        if prediction == "ai":

            st.error("Prediction: AI-Generated Image")

        else:

            st.success("Prediction: Real Image")

        st.write(f"Predicted class: **{prediction}**")

        st.write(f"Model score: **{score:.2f}%**")

        st.caption(
            "This is an experimental model score, not a calibrated "
            "probability or proof of image authenticity."
        )

st.divider()

st.caption("AI Image Detection System | Academic Project")
