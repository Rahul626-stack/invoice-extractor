# src/ocr_engine.py

import os
import cv2
import json
import pytesseract
from pytesseract import Output
from tqdm import tqdm
from config import PROC_DIR

# ================================
# WINDOWS ONLY (comment on Linux/macOS)
# ================================
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# Multilingual configuration
TESS_LANGS = "eng+hin+guj"

# OCR config:
# --oem 3 : LSTM engine
# --psm 6 : Assume a block of text
TESS_CONFIG = "--oem 3 --psm 6"


def extract_printed_tokens(image_path):
    """
    Run Tesseract OCR on full image and return JSON tokens.
    """
    img = cv2.imread(image_path)
    if img is None:
        return None

    data = pytesseract.image_to_data(
        img,
        lang=TESS_LANGS,
        config=TESS_CONFIG,
        output_type=Output.DICT
    )

    tokens = []
    n = len(data["text"])

    for i in range(n):
        text = data["text"][i].strip()
        conf = float(data["conf"][i])

        if text == "" or conf < 0:
            continue

        x = int(data["left"][i])
        y = int(data["top"][i])
        w = int(data["width"][i])
        h = int(data["height"][i])

        tokens.append({
            "text": text,
            "bbox": [x, y, x + w, y + h],
            "confidence": conf / 100.0,  # normalize to 0–1
            "type": "printed"
        })

    return {
        "image": os.path.basename(image_path),
        "tokens": tokens
    }


def save_ocr_json(ocr_json, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    name = os.path.splitext(ocr_json["image"])[0]
    path = os.path.join(output_dir, f"{name}.json")

    with open(path, "w", encoding="utf-8") as f:
        json.dump(ocr_json, f, indent=2, ensure_ascii=False)


def run_ocr_on_dataset(
    image_dir=PROC_DIR,
    output_dir="extraction/ocr"
):
    """
    Run OCR on all images and save JSON outputs.
    """
    image_files = [
        f for f in os.listdir(image_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    print(f"[INFO] Running Tesseract OCR on {len(image_files)} images")

    for img_name in tqdm(image_files, desc="OCR"):
        img_path = os.path.join(image_dir, img_name)
        ocr_json = extract_printed_tokens(img_path)

        if ocr_json is not None:
            save_ocr_json(ocr_json, output_dir)

    print("[INFO] OCR extraction completed.")


if __name__ == "__main__":
    run_ocr_on_dataset()
