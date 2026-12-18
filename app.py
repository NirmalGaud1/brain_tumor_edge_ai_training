import json
import time
from pathlib import Path
import pandas as pd
import streamlit as st
import torch
from PIL import Image
from torchvision import transforms

BASE = Path(__file__).parent
torch.backends.quantized.engine = 'x86' if 'x86' in torch.backends.quantized.supported_engines else 'fbgemm'

@st.cache_resource
def load():
    model = torch.jit.load(str(BASE / 'mobilenet_int8.pt'), map_location='cpu').eval()
    labels = json.loads((BASE / 'labels.json').read_text())
    return model, labels

tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

st.title('Brain Tumor MRI Classifier')
st.caption('Quantized MobileNetV2. Educational demo only, not for medical diagnosis.')
model, labels = load()
file = st.file_uploader('Upload a brain MRI image', type=['png', 'jpg', 'jpeg'])
if file:
    image = Image.open(file).convert('RGB')
    st.image(image, width=300)
    start = time.perf_counter()
    with torch.no_grad():
        probs = torch.softmax(model(tf(image).unsqueeze(0)), 1)[0].numpy()
    ms = (time.perf_counter() - start) * 1000
    best = int(probs.argmax())
    a, b, c = st.columns(3)
    a.metric('Prediction', labels[best])
    b.metric('Confidence', f'{probs[best]:.1%}')
    c.metric('Latency', f'{ms:.1f} ms')
    st.bar_chart(pd.DataFrame({'Probability': probs}, index=labels))
