import json, os
from ultralytics import YOLO
from pathlib import Path

model = YOLO('runs/detect/car_y8s_exp/weights/best.pt')
source = 'dataset/images/test'
out_json = 'predictions_test.json'
res_list = []

for img_path in sorted(Path(source).glob('*')):
    if img_path.suffix.lower() not in ('.jpg','.png','.jpeg'): continue
    results = model.predict(source=str(img_path), conf=0.25, save=False, verbose=False)
    r = results[0]
    detections = []
    if hasattr(r, 'boxes') and len(r.boxes)>0:
        boxes = r.boxes.xyxy.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()
        cls = r.boxes.cls.cpu().numpy().astype(int)
        for b, c, cl in zip(boxes, confs, cls):
            x1,y1,x2,y2 = map(float, b)
            detections.append({
                'class_id': int(cl),
                'class_name': model.names[int(cl)],
                'confidence': float(c),
                'bbox': [x1,y1,x2,y2]
            })
    res_list.append({'image': str(img_path), 'detections': detections})

with open(out_json,'w',encoding='utf-8') as f:
    json.dump(res_list, f, indent=2, ensure_ascii=False)
print('Saved', out_json)
