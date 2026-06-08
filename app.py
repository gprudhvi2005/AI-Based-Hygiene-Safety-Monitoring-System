# app.py - Streamlit app for YOLOv8 inference
# AI-Based Hygiene & Safety Monitoring System
import streamlit as st
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import io
import os
import yaml
from pathlib import Path
from ultralytics import YOLO
import torch

# CONFIG - Relative paths for portability across machines
MODEL_PATH = Path("runs/detect/kitchen_yolov8_optimized/weights/best.pt")
DATA_YAML = Path("data.yaml")

# Default inference settings
USE_TILING = True
TILE_SIZE = 768
TILE_OVERLAP = 0.25
CONF_THRESH = 0.25

st.set_page_config(
    layout="wide",
    page_title="AI Hygiene & Safety Monitor",
    page_icon="🛡️"
)

st.title("🛡️ AI-Based Hygiene & Safety Monitoring System")
st.markdown("Upload a kitchen image to detect **PPE compliance**, **pests**, and **food freshness** using YOLOv8.")

# Validate files exist
@st.cache_data
def validate_files():
    errors = []
    if not MODEL_PATH.exists():
        errors.append(f"Model not found at: {MODEL_PATH.absolute()}")
    if not DATA_YAML.exists():
        errors.append(f"data.yaml not found at: {DATA_YAML.absolute()}")
    return errors

errors = validate_files()
if errors:
    st.error("Configuration errors:")
    for err in errors:
        st.error(f"• {err}")
    st.info("Please ensure the model weights and data.yaml are in the correct location.")
    st.stop()

# Load class names from data.yaml
@st.cache_data
def load_class_names(yaml_path):
    try:
        with open(yaml_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return data.get("names", [])
    except Exception as e:
        st.error(f"Error loading data.yaml: {e}")
        return []

CLASS_NAMES = load_class_names(DATA_YAML)

# Load model with error handling
@st.cache_resource
def load_model(path):
    try:
        model = YOLO(path)
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

model = load_model(MODEL_PATH)
if model is None:
    st.stop()

# Detect available device
device = 'cuda' if torch.cuda.is_available() else 'cpu'
st.sidebar.info(f"Using device: {device.upper()}")

# Sidebar controls
st.sidebar.markdown("**Inference Settings**")
use_tiling = st.sidebar.checkbox("Use tiled inference (better for tiny objects)", value=USE_TILING)

if use_tiling:
    tile_size = st.sidebar.number_input("Tile size", min_value=256, max_value=2048, value=TILE_SIZE, step=128)
    tile_overlap = st.sidebar.slider("Tile overlap", 0.0, 0.6, value=TILE_OVERLAP, step=0.05)
else:
    tile_size = TILE_SIZE
    tile_overlap = TILE_OVERLAP

conf_thres = st.sidebar.slider("Confidence threshold", 0.05, 0.95, value=CONF_THRESH, step=0.05)

# Main upload area
uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if uploaded is not None:
    try:
        img = Image.open(uploaded).convert("RGB")
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Original Image")
            st.image(img, use_container_width=True)
        
        img_arr = np.array(img)[:, :, ::-1]  # RGB to BGR

        with st.spinner("Running inference..."):
            dets = []
            
            if use_tiling:
                # Check if tiling module is available
                try:
                    from tiling_inference import run_tiled_inference
                    dets = run_tiled_inference(
                        model, img_arr, 
                        tile_size=int(tile_size), 
                        overlap=tile_overlap, 
                        conf=conf_thres
                    )
                except ImportError:
                    st.error("tiling_inference.py not found. Falling back to standard inference.")
                    use_tiling = False
            
            if not use_tiling:
                # Standard inference
                results = model.predict(
                    source=np.array(img), 
                    conf=conf_thres, 
                    imgsz=1024, 
                    device=device, 
                    verbose=False
                )
                
                if len(results) > 0:
                    r = results[0]
                    if hasattr(r, 'boxes') and len(r.boxes) > 0:
                        xyxy = r.boxes.xyxy.cpu().numpy()
                        confs = r.boxes.conf.cpu().numpy()
                        cls = r.boxes.cls.cpu().numpy()
                        
                        for (x1, y1, x2, y2), c, cc in zip(xyxy, confs, cls):
                            if c >= conf_thres:
                                dets.append([float(x1), float(y1), float(x2), float(y2), float(c), int(cc)])

        # Draw boxes on image
        draw = ImageDraw.Draw(img)
        
        # Load font with fallback
        try:
            font = ImageFont.truetype("DejaVuSans.ttf", 18)
        except:
            try:
                font = ImageFont.truetype("arial.ttf", 18)
            except:
                font = ImageFont.load_default()

        class_counts = {}
        for (x1, y1, x2, y2, conf, cls) in dets:
            label = CLASS_NAMES[cls] if cls < len(CLASS_NAMES) else f"class_{cls}"
            class_counts[label] = class_counts.get(label, 0) + 1
            
            # Draw bounding box
            draw.rectangle([x1, y1, x2, y2], outline="red", width=3)
            
            # Draw label with background
            txt = f"{label} {conf:.2f}"
            
            # Use getbbox instead of deprecated getsize
            bbox = draw.textbbox((x1, y1), txt, font=font)
            tw = bbox[2] - bbox[0]
            th = bbox[3] - bbox[1]
            
            # Background rectangle for text
            draw.rectangle([x1, y1 - th - 4, x1 + tw + 4, y1], fill="red")
            draw.text((x1 + 2, y1 - th - 2), txt, fill="white", font=font)

        # Display results
        with col2:
            st.subheader("Detection Results")
            
            if dets:
                st.metric("Total Detections", len(dets))
                
                # Show counts by class
                st.markdown("**Detected Objects:**")
                for cls_name, count in sorted(class_counts.items()):
                    st.write(f"• {cls_name}: {count}")
                
                st.image(img, use_column_width=True)
                
                # Download button
                buf = io.BytesIO()
                img.save(buf, format="PNG")
                st.download_button(
                    label="📥 Download Annotated Image",
                    data=buf.getvalue(),
                    file_name="detections.png",
                    mime="image/png"
                )
            else:
                st.warning(f"No detections found above confidence threshold ({conf_thres:.2f})")
                st.info("Try lowering the confidence threshold in the sidebar.")
    
    except Exception as e:
        st.error(f"Error processing image: {e}")
        st.exception(e)

# Add footer with instructions
st.sidebar.markdown("---")
st.sidebar.markdown("### Instructions")
st.sidebar.markdown("""
1. Upload a kitchen image
2. Adjust confidence threshold
3. Enable tiling for small objects
4. Download annotated results
""")