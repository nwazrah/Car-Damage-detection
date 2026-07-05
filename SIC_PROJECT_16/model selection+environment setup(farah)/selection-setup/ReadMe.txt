# Car Damage Detection Pipeline

## Project Overview
This project implements a pipeline for training and validating a YOLOv8-based object detection model to detect and classify different types of car damage. The pipeline includes dataset preparation, training, verification, inference, and exporting results.

## Directory Structure
```
car-damage-detection/
│
├── dataset/
│   ├── images/
│   │   ├── train/
│   │   ├── val/
│   │   └── test/
│   └── labels/
│       ├── train/
│       ├── val/
│       └── test/
│
├── car_damage.yaml
├── train_yolov8.py
├── verify_count_dataset.py
├── infer_to_json.py
└── README.txt
```

## Files Description
- car_damage.yaml: Dataset configuration file defining dataset splits and class names.
- train_yolov8.py: Script for training YOLOv8 with custom dataset.
- verify_count_dataset.py: Script to verify dataset integrity and count annotations per class.
- infer_to_json.py: Script for running inference on test images and exporting results to JSON format.
- **README.txt**: Documentation of the pipeline.

## Training Process
1. Model Initialization: YOLOv8s was used as the base model (`yolov8s.pt`).
2. Training Parameters:
   - Image size: 640
   - Epochs: configurable (initially tested with 3, later extended to 10 or more depending on resources)
   - Batch size: 16
   - Device: GPU (device=0)
3. Command Example:
   ```bash
   yolo train data=car_damage.yaml model=yolov8s.pt epochs=10 imgsz=640 batch=16 device=0 name=car_y8s_exp
   ```

## Validation and Inference
- Validation results are automatically stored in the `runs/detect/train*/` directory.
- Predictions on validation or test sets can be generated with:
   ```bash
   yolo predict model=runs/detect/train/weights/best.pt data=car_damage.yaml source=dataset/images/val save=True name=predict_final
   ```
- Inference to JSON using `infer_to_json.py` generates a structured output containing detections per image.

## Outputs

Trained weights
last.pt (final checkpoint after training)
best.pt (best-performing checkpoint during training)
Location: runs/detect/train*/weights/
Validation plots and metrics
Includes training/validation loss curves, precision–recall curves, and mAP scores.
Location: runs/detect/train*/
Files such as results.png, results.csv, and labels.jpg
Predicted images
Validation/test images with bounding boxes drawn on detected damages.
Location: runs/detect/predict*/
Dataset statistics
Produced by running verify_count_dataset.py.
Prints the count of objects per class and dataset split (train, val, test) to the terminal.
Not saved to a file unless redirected.

## Notes

- Ensure dataset format is YOLO-compatible: each image must have a corresponding `.txt` label file.
- Remove segmentation labels if present, as the current pipeline is configured for bounding box detection.
- Training can be resumed or restarted depending on available resources. Best practice is to save `best.pt` and `last.pt` for sharing with team members.
