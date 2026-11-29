import torch
from diffusers import AutoPipelineForText2Image

print("Loading model...")
pipe = AutoPipelineForText2Image.from_pretrained(
    "stabilityai/sd-turbo",
    torch_dtype=torch.float16,
    variant="fp16",
)
pipe = pipe.to("mps")

prompt = "a red toy car on a white background, studio lighting"

print("Generating image...")
image = pipe(prompt, num_inference_steps=2, guidance_scale=0.0).images[0]

image.save("output.png")
print("Done! Saved as output.png")