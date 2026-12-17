"""Interactive forward-pass demonstration. Run: streamlit run examples/streamlit_app.py."""
import pandas as pd
import streamlit as st
import torch
from PIL import Image, UnidentifiedImageError

from beam_prediction.data import image_transform
from beam_prediction.demo_inputs import demo_features, sample_image
from beam_prediction.models import ImageOnly, SyntheticOnly, ImageSyntheticFusion, GeometryFusion

st.set_page_config(page_title="CSI-Image | Beam Prediction Lab", page_icon="📡",
                   layout="wide")
st.title("CSI-Image · Beam Prediction Lab")
st.caption("Interactive RGB and position-proxy fusion · 32 candidate beams")
st.warning("Demonstration only: all model weights are randomly initialized. "
           "Features use artificial reference statistics; scores are not validated beam predictions.")


@st.cache_resource
def create_models():
    torch.manual_seed(42)
    image = ImageOnly(pretrained=False).eval()
    synthetic = SyntheticOnly().eval()
    fused = ImageSyntheticFusion(image, synthetic).eval()
    full = GeometryFusion(fused).eval()
    return image, synthetic, fused, full


with st.sidebar:
    st.header("Configure input")
    upload = st.file_uploader("Camera frame (optional)", type=["png", "jpg", "jpeg", "webp"])
    x = st.slider("Horizontal x", -2.0, 2.0, 0.75, 0.05)
    y = st.slider("Horizontal y", -2.0, 2.0, 0.40, 0.05)
    has_previous = st.checkbox("Include a previous sample")
    previous = None
    if has_previous:
        previous = (st.slider("Previous x", -2.0, 2.0, 0.55, 0.05),
                    st.slider("Previous y", -2.0, 2.0, 0.25, 0.05))
    selected = st.selectbox("Predictor", ["Full fusion", "Image + synthetic",
                                          "Image only", "Synthetic only"])
    k = st.slider("Candidate beams (k)", 1, 10, 5)
    run = st.button("Run model forward pass", type="primary", use_container_width=True)

try:
    image = sample_image() if upload is None else Image.open(upload).convert("RGB")
    if image.width * image.height > 16_000_000:
        st.error("Use an image smaller than 16 megapixels.")
        st.stop()
except (OSError, UnidentifiedImageError):
    st.error("The uploaded file is not a readable RGB image.")
    st.stop()

raw, geometry, proxy = demo_features(x, y, previous)
left, right = st.columns([1, 1])
with left:
    st.subheader("RGB input")
    st.image(image, caption="Artificial sample image" if upload is None else "Locally supplied image",
             width=320)
    st.caption("Evaluation preprocessing: resize → center crop → normalize; 3 × 224 × 224.")
with right:
    st.subheader("Position-derived features")
    a, b, c = st.columns(3)
    a.metric("Range", f'{raw["r"]:.3f}')
    b.metric("Displacement", f'{raw["displacement"]:.3f}')
    c.metric("Heading (rad)", f'{raw["heading"]:.3f}')
    t1, t2 = st.tabs(["Synthetic (11)", "Geometry (15)"])
    with t1:
        st.dataframe(proxy.rename("Normalized feature").to_frame(), use_container_width=True)
    with t2:
        st.dataframe(geometry.rename("Standardized feature").to_frame(), use_container_width=True)

st.subheader("Staged architecture")
st.markdown("**RGB 1,536** + **Synthetic 256** → 1,792 → 512 → **256**  "
            "  \n**Geometry 15 → 128 → 96** + **Fusion 256** → 352 → 768 → 384 → **32**")
if run:
    with st.spinner("Executing the untrained network on CPU…"):
        image_model, synthetic_model, fusion, full = create_models()
        rgb = image_transform(training=False)(image).unsqueeze(0)
        geo = torch.tensor(geometry.to_numpy(dtype="float32")).unsqueeze(0)
        radio = torch.tensor(proxy.to_numpy(dtype="float32")).unsqueeze(0)
        with torch.inference_mode():
            logits = {
                "Full fusion": lambda: full(rgb, geo, radio),
                "Image + synthetic": lambda: fusion(rgb, radio),
                "Image only": lambda: image_model(rgb),
                "Synthetic only": lambda: synthetic_model(radio),
            }[selected]()
            scores = logits.softmax(dim=1)[0]
            values, indices = scores.topk(k)
    st.subheader("Untrained example output")
    st.caption(f"{selected} · logits shape {tuple(logits.shape)} · NOT operational beam recommendations")
    result = pd.DataFrame({"Beam index": indices.tolist(), "Random-model score": values.tolist()})
    result["Beam"] = result["Beam index"].map(lambda i: f"Beam {i:02d}")
    st.bar_chart(result.set_index("Beam")[["Random-model score"]])
    st.dataframe(result.drop(columns="Beam"), hide_index=True, use_container_width=True)
else:
    st.info("Choose a predictor and run a forward pass to inspect its 32-class output.")
