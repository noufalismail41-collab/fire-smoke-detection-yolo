from ultralytics import YOLO

def main():
    # 1. Load a pre-trained YOLOv8 nano model
    model = YOLO("yolov8n.pt")   # 'n' = nano, fastest for beginners

    # 2. Train on our dataset
    model.train(
        data="data/data.yaml",   # path to dataset config
        epochs=30,               # training cycles
        imgsz=640,               # image size
        batch=8                  # adjust for your system
    )

if __name__ == "__main__":
    main()


    
