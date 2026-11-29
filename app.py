import os
os.environ["HF_HUB_OFFLINE"] = "1"  # never go online, use the saved model only

import time
import torch
import streamlit as st
from diffusers import AutoPipelineForText2Image

st.set_page_config(page_title="Offline Text to Image", page_icon="🎨")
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

prompt = st.text_area(
    "Describe your image",
    "a red toy car on a white background, studio lighting",
)
steps = st.slider("Quality steps (more = slower)", 1, 4, 2)
seed = st.number_input("Seed (same seed = same image)", value=42, step=1)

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

    st.image(image, caption=prompt)
    st.success(f"Saved to {path}")