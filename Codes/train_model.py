from ultralytics import YOLO

# Load pre-trained YOLOv8 CNN model
model = YOLO("yolov8n.pt")

# Train on your traffic dataset
model.train(
    data=r"E:\TY\Sem VI\CTAIML\CNN\data.yaml",
    epochs=50,
    imgsz=640,
    batch=8,
    device=0     # if you have NVIDIA GPU, use device=0
)