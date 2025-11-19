from ultralytics import YOLO

# 1. Cargar un modelo preentrenado (transfer learning)
model = YOLO("yolov8s.pt")  # o yolov8n.pt si querés algo más liviano

# 2. Entrenar
model.train(
    data="TACO.yaml",  # tu YAML
    epochs=50,               # podés ajustar
    imgsz=640,
    batch=16,                # si te da error de memoria, bajalo a 8 o 4
    workers=2,
    name="taco_trash_yolov8s"
)
