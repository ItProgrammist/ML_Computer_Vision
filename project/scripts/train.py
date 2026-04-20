from ultralytics import YOLO
import logging

logging.basicConfig(filename="data/log_file.log", level=logging.INFO)

def main():
    logging.info("Starting training...")

    model = YOLO("yolov8n.pt")

    model.train(
        data="configs/dataset.yaml",
        epochs=50,
        imgsz=640,
        batch=16,
        name="license_plate_model"
    )

    logging.info("Training finished.")

if __name__ == "__main__":
    main()