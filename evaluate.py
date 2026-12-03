import argparse,json
from ultralytics import YOLO
p=argparse.ArgumentParser(); p.add_argument('--data',required=True); p.add_argument('--weights',required=True,nargs='+'); p.add_argument('--device',default='cpu'); a=p.parse_args()
results=[]
for weights in a.weights:
    m=YOLO(weights).val(data=a.data,split='test',device=a.device,imgsz=640,plots=True)
    results.append(dict(weights=weights,precision=float(m.box.mp),recall=float(m.box.mr),map50=float(m.box.map50),map50_95=float(m.box.map),speed_ms=m.speed))
print(json.dumps(results,indent=2)); open('evaluation.json','w').write(json.dumps(results,indent=2))
