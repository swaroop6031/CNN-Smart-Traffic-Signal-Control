from ultralytics import YOLO
model = YOLO(r"runs\detect\train3\weights\best.pt")
model.predict(
    source=r"E:\TY\Sem VI\CTAIML\CNN\test1.png",
    conf=0.25,
    save=True
)