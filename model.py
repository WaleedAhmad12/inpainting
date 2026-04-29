import torch
from PIL import Image
from diffusers import StableDiffusionInpaintPipeline


def run_model(image_path, mask_path, prompt, output_path,steps, guidance, strength):

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("Loading model...")

    pipe = StableDiffusionInpaintPipeline.from_pretrained(
        "runwayml/stable-diffusion-inpainting",
        torch_dtype=torch.float16 if device == "cuda" else torch.float32
    ).to(device)

    pipe.enable_attention_slicing()

    image = Image.open(image_path).convert("RGB")

    mask_image = Image.open(mask_path).convert("L")

    print("Running inpainting...")

    result = pipe(
        prompt=prompt,
        image=image,
        mask_image=mask_image,
        num_inference_steps=steps,
        guidance_scale=guidance,
        strength=strength
    ).images[0]

    result.save(output_path)

    print(f"Saved: {output_path}")