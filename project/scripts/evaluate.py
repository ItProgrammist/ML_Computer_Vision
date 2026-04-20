from ultralytics import YOLO
import logging

logging.basicConfig(filename="data/log_file.log", level=logging.INFO)

def main():
    logging.info("Starting evaluation...")

    model = YOLO("weights/best.pt")
    metrics = model.val()

    print(metrics)
    logging.info(f"Metrics: {metrics}")

if __name__ == "__main__":
    main()