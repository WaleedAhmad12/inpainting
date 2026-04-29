import cv2
import numpy as np
import os
import requests
from datetime import datetime

def image_download(image_path):

    output_dir = "data/input_images"

    if image_path.startswith("http"):
        print(f"Downloading image from URL: {image_path}")

        response = requests.get(image_path)
        response.raise_for_status()

        os.makedirs(output_dir, exist_ok=True)

        timestamp = datetime.now().strftime("%H%M%S")
        output_path = os.path.join(output_dir, f"image_{timestamp}.jpg")

        with open(output_path, "wb") as f:
            f.write(response.content)

        print(f"Saved image: {output_path}")
        return output_path

    print(f"Using local image: {image_path}")
    return image_path


brush_size = 20
drawing = False
mask_layer = None


def draw(event, x, y, flags, param):
    global drawing, mask_layer, brush_size

    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True

    elif event == cv2.EVENT_MOUSEMOVE and drawing:
        cv2.circle(mask_layer, (x, y), brush_size, 255, -1)

    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False


def get_mask(image_path, brush, mask_path):

    global mask_layer, brush_size
    brush_size = brush

    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError("Image not found")

    h, w = img.shape[:2]
    mask_layer = np.zeros((h, w), dtype=np.uint8)

    os.makedirs(mask_path, exist_ok=True)
    save_path = os.path.join(mask_path, "mask.png")

    window = "Draw Mask (S=save, R=reset, ESC=exit)"
    cv2.namedWindow(window)
    cv2.setMouseCallback(window, draw)

    while True:

        overlay = img.copy()
        red = np.zeros_like(img)
        red[:, :, 2] = mask_layer
        overlay = cv2.addWeighted(overlay, 0.7, red, 0.5, 0)

        cv2.imshow(window, overlay)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('r'):
            mask_layer[:] = 0
            print("Mask cleared")

        elif key == ord('s'):
            if mask_layer.max() == 0:
                print("Mask empty")
                continue

            cv2.imwrite(save_path, mask_layer)
            print(f"Mask saved: {save_path}")
            break

        elif key == 27:
            cv2.destroyAllWindows()
            raise SystemExit("Exited")

    cv2.destroyAllWindows()
    return mask_layer