from pathlib import Path
import json, csv, time
import cv2
from engine import Detection, SafetyEngine, annotate, canonical

def demo_detections(i):
    x=30+i*3
    return [Detection('person',(x,60,x+65,220),1),Detection('vest',(x+10,110,x+55,160)),Detection('person',(300,60,365,220),2),Detection('helmet',(310,62,355,85)),Detection('vest',(310,110,355,160))]

def run_video(source, output, weights=None, demo=False, zone=((.35,.4),(.65,.4),(.65,.95),(.35,.95)), confirm=3, confidence=.35, progress=None):
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    cap=cv2.VideoCapture(str(source)); writer=None
    if not cap.isOpened(): cap.release(); raise ValueError('Cannot open video')
    try:
        fps=cap.get(cv2.CAP_PROP_FPS) or 25; total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); model=None
        if not demo:
            if not weights: raise ValueError('Provide trained PPE weights')
            from ultralytics import YOLO
            model=YOLO(str(weights)); names={canonical(n) for n in model.names.values()}
            if not {'person','helmet','vest'}<=names: raise ValueError(f'Model must include person, helmet and vest classes. Found {names}')
        engine=SafetyEngine(confirm=confirm); i=0; start=time.perf_counter()
        while True:
            ok,frame=cap.read()
            if not ok: break
            h,w=frame.shape[:2]; polygon=[(int(x*w),int(y*h)) for x,y in zone]
            if writer is None:
                writer=cv2.VideoWriter(str(output/'annotated.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h))
                if not writer.isOpened(): raise RuntimeError('Video encoder unavailable')
            if demo: detections=demo_detections(i)
            else:
                result=model.track(frame,persist=True,tracker='bytetrack.yaml',conf=confidence,verbose=False)[0]
                detections=[]
                for box in result.boxes:
                    label=canonical(result.names[int(box.cls.item())]); tid=int(box.id.item()) if box.id is not None else None
                    detections.append(Detection(label,tuple(box.xyxy[0].tolist()),tid,float(box.conf.item())))
            events,status=engine.step(detections,polygon,i/fps); annotated=annotate(frame,detections,polygon,status)
            if demo: cv2.putText(annotated,'SIMULATED DETECTIONS - NOT AI INFERENCE',(8,25),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,0,255),2)
            for event in events:
                name=f'incident_{len(engine.events)}_{i}_{event["worker_id"]}_{event["rule"]}.jpg'
                if not cv2.imwrite(str(output/name),annotated): raise IOError('Could not save incident image')
                event['image']=name
            writer.write(annotated); i+=1
            if progress and i%10==0: progress(i,total,annotated)
        if not i: raise ValueError('No readable frames')
        summary={'mode':'simulated' if demo else 'model','frames':i,'processing_fps':round(i/max(.001,time.perf_counter()-start),2),'unique_track_ids':len(engine.workers),'flagged_track_ids':len(engine.violators),'events':len(engine.events)}
        (output/'summary.json').write_text(json.dumps(summary,indent=2))
        (output/'events.json').write_text(json.dumps(engine.events,indent=2))
        with (output/'events.csv').open('w',newline='') as f:
            writer_csv=csv.DictWriter(f,fieldnames=['worker_id','rule','time_seconds','image']); writer_csv.writeheader(); writer_csv.writerows(engine.events)
        return summary,engine.events
    finally:
        cap.release()
        if writer is not None: writer.release()

def make_demo(path):
    import numpy as np
    writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),15,(480,270))
    if not writer.isOpened(): raise RuntimeError('Cannot create demo')
    for i in range(60):
        frame=np.full((270,480,3),225,np.uint8)
        for d in demo_detections(i):
            x,y,r,b=map(int,d.box); cv2.rectangle(frame,(x,y),(r,b),(100,100,100) if d.label=='person' else (0,200,220),-1)
        writer.write(frame)
    writer.release()
