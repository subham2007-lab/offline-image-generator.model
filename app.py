import os
os.environ["HF_HUB_OFFLINE"] = "1"  # never go online, use the saved model only

import io
import glob
import time
import torch
import streamlit as st
from diffusers import AutoPipelineForText2Image

st.set_page_config(page_title="Offline Text to Image", page_icon="🎨", layout="wide")
st.title("🎨 Offline Text to Image")
st.caption("Runs fully on your Mac. Free and unlimited.")


@st.cache_resource
def load_model():
    pipe = AutoPipelineForText2Image.from_pretrained(
        "stabilityai/sd-turbo",
        dtype=torch.float16,
        variant="fp16",
    )
    return pipe.to("mps")


pipe = load_model()

# Remember the last image so the download button does not make it disappear
if "last" not in st.session_state:
    st.session_state.last = None

tab_create, tab_gallery = st.tabs(["Create", "Gallery"])

with tab_create:
    prompt = st.text_area(
        "Describe your image",
        "a red toy car on a white background, studio lighting",
    )
    col1, col2 = st.columns(2)
    steps = col1.slider("Quality steps (more = slower)", 1, 4, 2)
    seed = col2.number_input("Seed (same seed = same image)", value=42, step=1)

    if st.button("Generate"):
        with st.spinner("Generating..."):
            generator = torch.Generator("cpu").manual_seed(int(seed))
            image = pipe(
                prompt,
                num_inference_steps=steps,
                guidance_scale=0.0,
                generator=generator,
            ).images[0]

        os.makedirs("outputs", exist_ok=True)
        path = f"outputs/image_{int(time.time())}.png"
        image.save(path)

        buf = io.BytesIO()
        image.save(buf, format="PNG")
        st.session_state.last = {"bytes": buf.getvalue(), "prompt": prompt, "path": path}

    last = st.session_state.last
    if last:
        st.image(last["bytes"], caption=last["prompt"])
        st.download_button(
            "Download image",
            data=last["bytes"],
            file_name=os.path.basename(last["path"]),
            mime="image/png",
        )
        st.success(f"Saved to {last['path']}")

with tab_gallery:
    files = sorted(glob.glob("outputs/*.png"), reverse=True)
    if not files:
        st.info("No images yet. Generate one in the Create tab.")
    else:
        st.caption(f"{len(files)} saved images (showing the newest 24)")
        cols = st.columns(4)
        for i, f in enumerate(files[:24]):
            cols[i % 4].image(f)