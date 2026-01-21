import os

BASE_DIR = os.path.dirname(os.path.dirname(__file__))

RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
PROC_DIR = os.path.join(BASE_DIR, "data", "images")
YOLO_MODEL = os.path.join(BASE_DIR, "models", "yolo", "best.pt")

CONF_SIGNATURE = 0.5
CONF_STAMP = 0.5
