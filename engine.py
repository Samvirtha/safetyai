"""Detection-independent safety rules. Coordinates are pixel xyxy."""
from dataclasses import dataclass
from typing import Optional
import cv2
import numpy as np

@dataclass
class Detection:
    label: str
    box: tuple
    track_id: Optional[int] = None
    confidence: float = 1.0

ALIASES = {'person':'person','worker':'person','helmet':'helmet','hardhat':'helmet','hard hat':'helmet','safety helmet':'helmet','vest':'vest','safety vest':'vest','safety-vest':'vest'}
def canonical(name):
    return ALIASES.get(name.lower().strip().replace('_',' '), name.lower().strip())

def associate(person, items, kind):
    x,y,r,b=person.box
    if r<=x or b<=y: return False
    lo,hi=(0,.35) if kind=='helmet' else (.18,.78)
    for item in items:
        if item.label!=kind: continue
        a,c,d,e=item.box; cx=(a+d)/2; cy=(c+e)/2
        if x<=cx<=r and y+lo*(b-y)<=cy<=y+hi*(b-y):
            return True
    return False

class SafetyEngine:
    def __init__(self, confirm=3, clear=3, ppe=('helmet','vest')):
        self.confirm=confirm; self.clear=clear; self.ppe=ppe
        self.states={}; self.events=[]; self.workers=set(); self.violators=set()
    def step(self, detections, polygon, timestamp):
        new=[]; active=set(); statuses={}
        for p in detections:
            if p.label!='person' or p.track_id is None: continue
            tid=p.track_id; self.workers.add(tid)
            x,y,r,b=p.box
            # Assign each PPE item to its nearest eligible worker, not multiple workers.
            owned=[]
            for item in detections:
                if item.label not in self.ppe: continue
                candidates=[q for q in detections if q.label=='person' and associate(q,[item],item.label)]
                if candidates:
                    cx=(item.box[0]+item.box[2])/2
                    owner=min(candidates,key=lambda q:abs(cx-(q.box[0]+q.box[2])/2)/max(1,q.box[2]-q.box[0]))
                    if owner is p: owned.append(item)
            rules={f'{kind}_not_detected':not associate(p,owned,kind) for kind in self.ppe}
            rules['restricted_zone']=bool(len(polygon)>=3 and cv2.pointPolygonTest(np.asarray(polygon,dtype=np.float32),((x+r)/2,float(b)),False)>=0)
            statuses[tid]=[rule for rule,bad in rules.items() if bad]
            for rule,bad in rules.items():
                key=(tid,rule); active.add(key)
                state=self.states.setdefault(key,[0,0,False])
                if bad:
                    state[0]+=1; state[1]=0
                    if state[0]>=self.confirm and not state[2]:
                        state[2]=True; event={'worker_id':tid,'rule':rule,'time_seconds':round(timestamp,3)}
                        self.events.append(event); new.append(event); self.violators.add(tid)
                else:
                    state[0]=0; state[1]+=1
                    if state[1]>=self.clear: state[2]=False
        for key in self.states.keys()-active:
            self.states[key][0]=0 # missing tracks do not count as evidence of clearance
        return new,statuses

def annotate(frame,detections,polygon,statuses):
    out=frame.copy()
    if len(polygon)>=3: cv2.polylines(out,[np.asarray(polygon,dtype=np.int32)],True,(0,165,255),2)
    for d in detections:
        x,y,r,b=map(int,d.box); bad=statuses.get(d.track_id,[]) if d.label=='person' else []
        color=(0,0,230) if bad else (40,190,40)
        cv2.rectangle(out,(x,y),(r,b),color,2)
        label=f'{d.label} {d.track_id if d.track_id is not None else ""} {d.confidence:.2f}'
        cv2.putText(out,label,(x,max(15,y-5)),cv2.FONT_HERSHEY_SIMPLEX,.5,color,1)
    return out
