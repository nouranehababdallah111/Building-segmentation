import io

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps
from ultralytics import YOLO

st.set_page_config(page_title="Building Segmentation", page_icon="🏙️", layout="wide")

# Blueprint look: navy drafting paper, fine grid, amber buildings
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Archivo:wdth,wght@62..125,400..800&display=swap');
.stApp {
  background-color: #0E2A47;
  background-image: linear-gradient(rgba(143,200,255,.08) 1px, transparent 1px),
                    linear-gradient(90deg, rgba(143,200,255,.08) 1px, transparent 1px);
  background-size: 32px 32px;
}
.stApp, .stApp p, .stApp label, .stApp h1, .stApp h3 { color: #EAF1F7; font-family: 'Archivo', sans-serif; }
[data-testid="stSidebar"], [data-testid="stHeader"] { background: #0A2038; }
[data-testid="stFileUploaderDropzone"] { background: #0A2038; border: 1px dashed #8FC8FF; }
[data-testid="stFileUploaderDropzone"] * { color: #EAF1F7; }
[data-testid="stFileUploaderDropzone"] button, .stDownloadButton button { background: #16395E; }
[data-testid="stMetric"] { border-left: 3px solid #FFB000; padding-left: 14px; }
[data-testid="stMetric"] * { color: #EAF1F7; }
.title { font-size: clamp(2.2rem, 6vw, 4.5rem); font-weight: 800; font-stretch: 125%;
         line-height: 1; margin-bottom: .5rem; }
</style>
<div class="title">Building Segmentation</div>
<p>Upload an aerial or satellite image to find every building and measure its footprint.</p>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return YOLO("best.pt")


with st.sidebar:
    st.header("Settings")
    conf = st.slider("Confidence", 0.05, 0.95, 0.25, 0.05)
    opacity = st.slider("Mask opacity", 0.1, 0.9, 0.5, 0.05)
    color_hex = st.color_picker("Building color", "#FFB000")
    gsd = st.number_input("Meters per pixel (0 if unknown)", 0.0, 100.0, 0.0, 0.1)

file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png", "tif", "tiff"])
if not file:
    st.info("Upload a top-down image to start.")
    st.stop()

image = np.array(ImageOps.exif_transpose(Image.open(file)).convert("RGB"))
h, w = image.shape[:2]

with st.spinner("Finding buildings..."):
    # Ultralytics expects numpy input in BGR order
    res = load_model()(image[:, :, ::-1].copy(), conf=conf, retina_masks=True,
                       max_det=1000, verbose=False)[0]

if res.masks is None:
    st.warning("No buildings found. Lower the confidence or try a clearer top-down image.")
    st.stop()

masks = res.masks.data.cpu().numpy() > 0.5
scores = res.boxes.conf.cpu().numpy()
union = masks.any(axis=0)
color = np.array([int(color_hex[i:i + 2], 16) for i in (1, 3, 5)])

overlay = image.copy()
overlay[union] = (image[union] * (1 - opacity) + color * opacity).astype(np.uint8)

rows = []
for i, (mask, score) in enumerate(zip(masks, scores), 1):
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (255, 255, 255), max(1, w // 700))
    row = {"Building": i, "Confidence": round(float(score), 2), "Area (px)": int(mask.sum())}
    if gsd > 0:
        row["Area (m²)"] = round(float(mask.sum()) * gsd ** 2, 1)
    rows.append(row)
table = pd.DataFrame(rows)

c1, c2, c3 = st.columns(3)
c1.metric("Buildings", len(masks))
c2.metric("Built-up coverage", f"{union.mean():.1%}")
if gsd > 0:
    c3.metric("Total footprint", f"{union.sum() * gsd ** 2:,.0f} m²")
else:
    c3.metric("Average confidence", f"{scores.mean():.0%}")

# Before / after wipe
split = st.slider("Slide to compare: result on the left, original on the right", 0, 100, 100)
x = int(w * split / 100)
view = image.copy()
view[:, :x] = overlay[:, :x]
if 0 < x < w:
    view[:, max(0, x - 2):x + 2] = 255
st.image(view, use_container_width=True)


def png(array):
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    return buffer.getvalue()


d1, d2, d3 = st.columns(3)
d1.download_button("Download result", png(overlay), "result.png", "image/png")
d2.download_button("Download mask", png(union.astype(np.uint8) * 255), "mask.png", "image/png")
d3.download_button("Download table", table.to_csv(index=False).encode("utf-8-sig"),
                   "buildings.csv", "text/csv")

st.subheader("Buildings")
st.dataframe(table, hide_index=True, use_container_width=True)
