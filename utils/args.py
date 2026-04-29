import argparse

def parse_args():
    parser = argparse.ArgumentParser(description="Inpainting Project")

    parser.add_argument("--image_path", type=str, default="data/input_images",help="Image path or URL")

    parser.add_argument("--mask_path", type=str, default="data/masked_images",help="Folder to save mask")

    parser.add_argument("--brush", type=int, default=10,help="Brush size for mask drawing")

    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--guidance", type=float, default=8.5)
    parser.add_argument("--strength", type=float, default=0.85)

    parser.add_argument("--output_path", type=str,default="data/output_images/result.png",help="Output image path")

    return parser.parse_args()