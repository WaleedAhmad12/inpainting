import os

os.environ["HF_HOME"] = "./models/huggingface"

from utils.args import parse_args
from utils.utils import image_download, get_mask
from model import run_model


if __name__ == "__main__":

    args = parse_args()

    image_path = image_download(args.image_path)

    get_mask(image_path, args.brush, args.mask_path)

    prompt = input("Enter prompt: ")

    mask_path = os.path.join(args.mask_path, "mask.png")

    run_model(
        image_path=image_path,
        mask_path=mask_path,
        prompt=prompt,
        output_path=args.output_path,
        steps=args.steps,
        guidance=args.guidance,
        strength=args.strength
    )