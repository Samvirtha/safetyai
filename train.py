import argparse
from ultralytics import YOLO
p=argparse.ArgumentParser(); p.add_argument('--data',required=True); p.add_argument('--model',default='yolo11n.pt'); p.add_argument('--epochs',type=int,default=30); p.add_argument('--device',default='cpu'); a=p.parse_args()
YOLO(a.model).train(data=a.data,epochs=a.epochs,imgsz=640,device=a.device,project='runs/detect',name='ppe',exist_ok=True)
