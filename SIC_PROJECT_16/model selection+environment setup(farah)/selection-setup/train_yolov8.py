from ultralytics import YOLO

model = YOLO('yolov8s.pt')
model.train(
    data='car_damage.yaml',
    imgsz=640,   # deafult size from yolo .. better accurecy
    epochs=10,
    batch=16,
    device=0,   # GPU = 0, faster
    name='car_y8s_exp',
)
