import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np
import cv2
import matplotlib.pyplot as plt
from collections import Counter

st.set_page_config(
    page_title="Street Style Fashion System",
    page_icon="👗",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Background style
st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #fff0f5 0%, #ffe4e9 50%, #fff5f7 100%);
    }
    .floating-emoji {
        position: fixed;
        font-size: 2rem;
        opacity: 0.3;
        z-index: 0;
        pointer-events: none;
        animation: float 18s infinite ease-in-out;
    }
    @keyframes float {
        0%   { transform: translateY(0px) rotate(0deg); }
        50%  { transform: translateY(-60px) rotate(10deg); }
        100% { transform: translateY(0px) rotate(0deg); }
    }
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        text-align: center;
        color: #1f2937;
        margin-bottom: 0.3rem;
    }
    .sub-header {
        font-size: 1.05rem;
        text-align: center;
        color: #6b7280;
        margin-bottom: 1.8rem;
    }
    .metric-card {
        background: rgba(255, 255, 255, 0.9);
        border-radius: 14px;
        padding: 1rem;
        text-align: center;
        box-shadow: 0 2px 8px rgba(0,0,0,0.06);
        border: 1px solid #fce7f3;
    }
    .metric-value { font-size: 1.7rem; font-weight: 700; color: #db2777; }
    .metric-label { font-size: 0.85rem; color: #6b7280; }
    .section-title {
        font-size: 1.2rem;
        font-weight: 600;
        color: #1f2937;
        margin: 1.2rem 0 0.8rem 0;
    }
    .stButton > button {
        background: linear-gradient(135deg, #ec4899, #db2777);
        color: white;
        border: none;
        border-radius: 8px;
        font-weight: 500;
    }
</style>
""", unsafe_allow_html=True)

# Floating emojis (separate so it doesn't break layout)
st.markdown("""
<div class="floating-emoji" style="top:10%;left:6%;">👗</div>
<div class="floating-emoji" style="top:18%;left:82%;animation-delay:2s;">👕</div>
<div class="floating-emoji" style="top:30%;left:15%;animation-delay:4s;">👖</div>
<div class="floating-emoji" style="top:42%;left:88%;animation-delay:1s;">👟</div>
<div class="floating-emoji" style="top:55%;left:10%;animation-delay:3s;">🧥</div>
<div class="floating-emoji" style="top:68%;left:75%;animation-delay:5s;">👒</div>
<div class="floating-emoji" style="top:78%;left:25%;animation-delay:2.5s;">👜</div>
<div class="floating-emoji" style="top:85%;left:55%;animation-delay:4.5s;">👗</div>
<div class="floating-emoji" style="top:25%;left:50%;animation-delay:6s;">👕</div>
<div class="floating-emoji" style="top:48%;left:40%;animation-delay:1.5s;">🩳</div>
""", unsafe_allow_html=True)

st.markdown('<div class="main-header">Street Style Fashion System</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Intelligent Clothing Detection & Brand Recognition</div>', unsafe_allow_html=True)

@st.cache_resource
def load_models():
    try:
        person_model = YOLO("yolo11s.pt")
        cloth_model = YOLO("final.pt")
        brand_model = YOLO("brand_cls_real_yolo11s_best.pt")
        return person_model, cloth_model, brand_model, None
    except Exception as e:
        return None, None, None, str(e)

person_model, cloth_model, brand_model, load_error = load_models()

if load_error:
    st.error("Model loading failed. Please check that the following files are in the same folder as app.py:")
    st.code("yolo11s.pt\nfinal.pt\nbrand_cls_real_yolo11s_best.pt")
    st.caption(f"Error: {load_error}")
    st.stop()

CLOTH_MAP = {0: "top", 1: "outerwear/bottom", 2: "dress"}

def boxes_overlap(box1, box2, threshold=0.1):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    if x2 <= x1 or y2 <= y1:
        return False
    inter = (x2 - x1) * (y2 - y1)
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    return inter / max(area2, 1) > threshold

col_btn, _ = st.columns([1.3, 5])
with col_btn:
    show_details = st.button("See Detect Model Results")

uploaded_file = st.file_uploader("Upload a street-style image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    img_np = np.array(image)
    img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

    st.markdown('<div class="section-title">Detection Preview</div>', unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        st.image(image, use_container_width=True, caption="Original Image")

    with col2:
        with st.spinner("Analyzing..."):
            person_results = person_model.predict(img_bgr, classes=[0], conf=0.45, verbose=False)[0]

            clothing_labels = []
            brand_labels = []
            confidences = []
            detail_results = []
            clothing_boxes = []

            result_img = img_bgr.copy()

            if person_results.boxes is not None:
                for p_box in person_results.boxes:
                    px1, py1, px2, py2 = map(int, p_box.xyxy[0])
                    if (py2 - py1) < 60:
                        continue
                    cv2.rectangle(result_img, (px1, py1), (px2, py2), (180, 180, 180), 2)
                    crop = img_bgr[py1:py2, px1:px2]
                    if crop.size == 0:
                        continue

                    cloth_results = cloth_model.predict(crop, conf=0.35, iou=0.45, verbose=False)[0]
                    if cloth_results.boxes is not None:
                        for c_box in cloth_results.boxes:
                            cx1, cy1, cx2, cy2 = map(int, c_box.xyxy[0])
                            cls_id = int(c_box.cls[0])
                            conf = float(c_box.conf[0])
                            label = CLOTH_MAP.get(cls_id, f"class_{cls_id}")

                            fx1, fy1 = px1 + cx1, py1 + cy1
                            fx2, fy2 = px1 + cx2, py1 + cy2
                            color = (219, 39, 119)
                            cv2.rectangle(result_img, (fx1, fy1), (fx2, fy2), color, 2)
                            cv2.putText(result_img, f"{label} {conf:.2f}", (fx1, max(fy1-8, 15)),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

                            clothing_labels.append(label)
                            confidences.append(conf)
                            clothing_boxes.append({"box": [fx1, fy1, fx2, fy2], "label": label, "conf": conf})

            brand_results = brand_model.predict(img_bgr, conf=0.25, verbose=False)[0]
            detected_brands = []
            if brand_results.boxes is not None:
                for b_box in brand_results.boxes:
                    bx1, by1, bx2, by2 = map(int, b_box.xyxy[0])
                    b_cls = int(b_box.cls[0])
                    b_conf = float(b_box.conf[0])
                    b_name = brand_model.names.get(b_cls, f"brand_{b_cls}")
                    cv2.rectangle(result_img, (bx1, by1), (bx2, by2), (245, 158, 11), 2)
                    cv2.putText(result_img, f"{b_name} {b_conf:.2f}", (bx1, max(by1-8, 15)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (245, 158, 11), 1)
                    brand_labels.append(b_name)
                    confidences.append(b_conf)
                    detected_brands.append({"box": [bx1, by1, bx2, by2], "name": b_name, "conf": b_conf})

            for cloth in clothing_boxes:
                matched = [b["name"] for b in detected_brands if boxes_overlap(cloth["box"], b["box"])]
                detail_results.append({
                    "clothing": cloth["label"],
                    "conf": cloth["conf"],
                    "brands": matched if matched else ["No brand detected"]
                })

        result_rgb = cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB)
        st.image(result_rgb, use_container_width=True, caption="Detection Result")

    if show_details:
        st.markdown('<div class="section-title">Detailed Results</div>', unsafe_allow_html=True)
        if detail_results:
            for i, item in enumerate(detail_results, 1):
                st.markdown(f"**Item {i}** — {item['clothing']} · Confidence: {item['conf']:.2f}")
                st.caption("Brands: " + ", ".join(item["brands"]))
                st.divider()
        else:
            st.info("No clothing items detected.")

    st.markdown('<div class="section-title">Analysis</div>', unsafe_allow_html=True)
    m1, m2, m3 = st.columns(3)
    with m1:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{len(clothing_labels)}</div><div class="metric-label">Clothing Items</div></div>', unsafe_allow_html=True)
    with m2:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{len(brand_labels)}</div><div class="metric-label">Brands Detected</div></div>', unsafe_allow_html=True)
    with m3:
        avg_c = np.mean(confidences) if confidences else 0
        st.markdown(f'<div class="metric-card"><div class="metric-value">{avg_c:.0%}</div><div class="metric-label">Avg Confidence</div></div>', unsafe_allow_html=True)

    st.write("")
    c1, c2 = st.columns(2)
    with c1:
        if clothing_labels:
            counter = Counter(clothing_labels)
            fig, ax = plt.subplots(figsize=(4.5, 3.5))
            ax.pie(counter.values(), labels=counter.keys(), autopct="%1.1f%%",
                   colors=["#ec4899", "#f472b6", "#fb7185", "#fda4af"])
            ax.axis("equal")
            st.pyplot(fig)
            st.caption("Clothing Distribution")
    with c2:
        if brand_labels:
            b_counter = Counter(brand_labels)
            fig, ax = plt.subplots(figsize=(4.5, 3.5))
            ax.bar(list(b_counter.keys()), list(b_counter.values()), color="#db2777")
            plt.xticks(rotation=45, ha="right")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            st.pyplot(fig)
            st.caption("Brand Distribution")

    if confidences:
        fig, ax = plt.subplots(figsize=(7, 2.5))
        ax.hist(confidences, bins=8, color="#f472b6", edgecolor="white")
        ax.set_xlabel("Confidence")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        st.pyplot(fig)
        st.caption("Confidence Distribution")

else:
    st.info("Upload an image to start analysis.")
