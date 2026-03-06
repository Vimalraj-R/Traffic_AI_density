import streamlit as st
import torch
from transformers import YolosImageProcessor, YolosForObjectDetection
from PIL import Image, ImageDraw
import io

# Page Config
st.set_page_config(page_title="Traffic Density Analyzer", layout="wide")

# Styling
st.markdown("""
    <style>
    .main {
        background-color: #0e1117;
        color: #ffffff;
    }
    .stHeader {
        color: #ff4b4b;
    }
    .metric-card {
        background: rgba(255, 255, 255, 0.05);
        padding: 20px;
        border-radius: 10px;
        border: 1px solid rgba(255, 255, 255, 0.1);
        text-align: center;
    }
    </style>
    """, unsafe_allow_html=True)

st.title("🚦 AI Traffic Density Analyzer")
st.markdown("Monitor and analyze traffic density in real-time using deep learning.")

# Sidebar Configuration
st.sidebar.header("🔧 Detection Settings")
model_option = st.sidebar.selectbox(
    "Select Model",
    ("YOLOS Tiny (Fast)", "YOLOS Small (Balanced)", "YOLOS Base (Accurate)"),
    index=0
)

model_map = {
    "YOLOS Tiny (Fast)": "hustvl/yolos-tiny",
    "YOLOS Small (Balanced)": "hustvl/yolos-small",
    "YOLOS Base (Accurate)": "hustvl/yolos-base"
}

confidence_threshold = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.0,
    max_value=1.0,
    value=0.5,
    step=0.05
)

@st.cache_resource
def load_model(model_name):
    processor = YolosImageProcessor.from_pretrained(model_name)
    model = YolosForObjectDetection.from_pretrained(model_name)
    return processor, model

processor, model = load_model(model_map[model_option])

uploaded_file = st.file_uploader("Upload a traffic scene image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("Analysis View")
        with st.spinner("Processing image..."):
            inputs = processor(images=image, return_tensors="pt")
            outputs = model(**inputs)
            
            target_sizes = torch.tensor([image.size[::-1]])
            results = processor.post_process_object_detection(outputs, threshold=confidence_threshold, target_sizes=target_sizes)[0]
            
            draw = ImageDraw.Draw(image)
            # Expanded vehicle types to track
            vehicles = {'car': 0, 'bus': 0, 'truck': 0, 'motorcycle': 0, 'bicycle': 0}
            
            # Simple color mapping for visualization
            colors = {
                'car': '#ff4b4b',
                'bus': '#fffd80',
                'truck': '#00ff00',
                'motorcycle': '#00d4ff',
                'bicycle': '#ff00ff'
            }
            
            total_count = 0
            
            for score, label, box in zip(results["scores"], results["labels"], results["boxes"]):
                label_name = model.config.id2label[label.item()]
                if label_name in vehicles:
                    vehicles[label_name] += 1
                    total_count += 1
                    xmin, ymin, xmax, ymax = box.tolist()
                    
                    color = colors.get(label_name, "red")
                    draw.rectangle([xmin, ymin, xmax, ymax], outline=color, width=4)
                    
                    # Better label display
                    label_text = f"{label_name.capitalize()} {round(score.item()*100)}%"
                    draw.text((xmin, ymin - 10), label_text, fill=color)
            
            st.image(image, use_column_width=True, caption=f"Detected {total_count} vehicles")

    with col2:
        st.subheader("Traffic Report")
        
        # Density Status
        density = "Low"
        status_color = "green"
        if total_count > 15:
            density = "High"
            status_color = "red"
        elif total_count > 5:
            density = "Medium"
            status_color = "orange"
            
        st.markdown(f"### Density Level: <span style='color:{status_color}'>{density}</span>", unsafe_allow_html=True)
        
        st.write("---")
        st.metric("Total Vehicles", total_count)
        
        st.write("---")
        st.markdown("#### Vehicle Breakdown")
        for v_type, count in vehicles.items():
            if count > 0:
                st.write(f"- **{v_type.capitalize()}s**: {count}")
                
        if total_count == 0:
            st.info("No vehicles detected in this scene.")

else:
    st.info("Please upload an image to start the analysis.")
    # Example images or placeholders could go here
