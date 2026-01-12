import pathlib

# Fix PosixPath error for Windows
pathlib.PosixPath = pathlib.WindowsPath

import sys
from pathlib import Path
import torch
import cv2
import pyttsx3

# Add yolov5 directory to the path
sys.path.append(str(Path(__file__).resolve().parent / 'yolov5'))

from models.common import DetectMultiBackend
from utils.general import non_max_suppression
from utils.augmentations import letterbox

# Custom scale_coords function
def scale_coords(img1_shape, coords, img0_shape, ratio_pad=None):
    if ratio_pad is None:
        gain = min(img1_shape[0] / img0_shape[0], img1_shape[1] / img0_shape[1])
        pad = ((img1_shape[1] - img0_shape[1] * gain) / 2,
               (img1_shape[0] - img0_shape[0] * gain) / 2)
    else:
        gain = ratio_pad[0][0]
        pad = ratio_pad[1]

    coords[:, [0, 2]] -= pad[0]
    coords[:, [1, 3]] -= pad[1]
    coords[:, :4] /= gain
    coords[:, :4] = coords[:, :4].clamp(min=0)
    return coords

print("🚀 Script started")

# Load YOLOv5 model
device = torch.device('cpu')
model = DetectMultiBackend('best.pt', device=device)
stride, names, pt = model.stride, model.names, model.pt

# Initialize TTS engine
engine = pyttsx3.init()
engine.setProperty('rate', 150)

# Open webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    img0 = frame.copy()
    img = letterbox(img0, 640, stride=stride, auto=True)[0]
    img = img.transpose((2, 0, 1))[::-1].copy()  # HWC to CHW, BGR to RGB, and fix stride issue
    img = torch.from_numpy(img).to(device).float()
    img /= 255.0
    img = img.unsqueeze(0)

    pred = model(img, augment=False, visualize=False)
    pred = non_max_suppression(pred, 0.25, 0.45, None, False, max_det=1)

    for det in pred:
        if len(det):
            det[:, :4] = scale_coords(img.shape[2:], det[:, :4], img0.shape).round()

            for *xyxy, conf, cls in det:
                label = names[int(cls)]
                print(f"Detected: {label}")
                engine.say(label)
                engine.runAndWait()
                cv2.rectangle(img0, (int(xyxy[0]), int(xyxy[1])), (int(xyxy[2]), int(xyxy[3])), (0, 255, 0), 2)
                cv2.putText(img0, label, (int(xyxy[0]), int(xyxy[1]) - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    cv2.imshow('Sign Language Detection', img0)
    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
