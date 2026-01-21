# src/preprocess.py

import os
import cv2
import numpy as np
from tqdm import tqdm
from skimage import exposure
from config import RAW_DIR, PROC_DIR


def ensure_dir(path):
    """Create directory if it does not exist."""
    if not os.path.exists(path):
        os.makedirs(path)


def resize_image(img, max_dim=2000):
    """
    Resize image while keeping aspect ratio.
    Longest side = max_dim.
    """
    h, w = img.shape[:2]
    scale = max_dim / max(h, w)

    if scale < 1.0:
        new_w = int(w * scale)
        new_h = int(h * scale)
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    return img


def deskew_image_safe(gray, max_skew=15):
    """
    Deskew image safely without changing orientation.
    Only correct small skew angles.
    """
    coords = np.column_stack(np.where(gray > 0))
    if len(coords) < 50:
        return gray

    angle = cv2.minAreaRect(coords)[-1]

    # Normalize angle to [-45, 45]
    if angle < -45:
        angle = angle + 90

    # Skip large rotations (likely orientation)
    if abs(angle) > max_skew:
        return gray

    h, w = gray.shape
    center = (w // 2, h // 2)

    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(
        gray,
        M,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE
    )
    return rotated


def enhance_image(img):
    """
    OCR-safe preprocessing:
    - grayscale
    - denoise
    - contrast enhancement
    - SAFE deskew (no portrait flip)
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Denoising
    gray = cv2.fastNlMeansDenoising(gray, h=15)

    # Contrast enhancement
    p2, p98 = np.percentile(gray, (2, 98))
    gray = exposure.rescale_intensity(gray, in_range=(p2, p98))

    # Safe deskew
    gray = deskew_image_safe(gray)

    return gray


def process_single_image(img_path, save_path):
    """
    Process one image and save it.
    """
    img = cv2.imread(img_path)
    if img is None:
        return False

    img = resize_image(img)
    processed = enhance_image(img)

    cv2.imwrite(save_path, processed)
    return True


def preprocess_dataset():
    """
    Preprocess all images in RAW_DIR and save to PROC_DIR.
    """
    ensure_dir(PROC_DIR)

    image_files = [
        f for f in os.listdir(RAW_DIR)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    print(f"[INFO] Found {len(image_files)} images")

    for img_name in tqdm(image_files, desc="Preprocessing images"):
        input_path = os.path.join(RAW_DIR, img_name)
        output_path = os.path.join(PROC_DIR, img_name)

        success = process_single_image(input_path, output_path)
        if not success:
            print(f"[WARNING] Failed to process {img_name}")

    print("[INFO] Preprocessing completed.")


if __name__ == "__main__":
    preprocess_dataset()
