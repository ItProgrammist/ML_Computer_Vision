import logging
from typing import List, Dict
import numpy as np
from ultralytics import YOLO

# логирование
logging.basicConfig(
    filename="data/log_file.log",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

class My_LicensePlate_Model:
    def __init__(self, model_path: str = "weights/best.pt"):
        logging.info("Initializing model...")
        self.model = YOLO(model_path)

    def detect_plates(self, frame: np.ndarray) -> List[Dict]:
        logging.info("Processing frame...")

        results = self.model(frame)

        detections = []

        for box in results[0].boxes:
            x1, y1, x2, y2 = map(float, box.xyxy[0])
            conf = float(box.conf[0])

            detections.append({
                "bbox": [x1, y1, x2, y2],
                "confidence": conf
            })

        return detections