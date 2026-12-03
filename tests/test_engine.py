from engine import Detection,SafetyEngine
from pipeline import make_demo,run_video
import cv2

def test_debounce():
    e=SafetyEngine(confirm=2,clear=2,ppe=('helmet',)); p=Detection('person',(0,0,100,200),1); h=Detection('helmet',(20,0,80,30))
    assert not e.step([p],[],0)[0]
    assert len(e.step([p],[],1)[0])==1
    assert not e.step([p],[],2)[0]
    e.step([p,h],[],3); e.step([p,h],[],4)
    e.step([p],[],5); assert len(e.step([p],[],6)[0])==1

def test_zone():
    e=SafetyEngine(confirm=1,ppe=()); p=Detection('person',(0,0,100,100),1)
    assert e.step([p],[(0,90),(100,90),(100,110),(0,110)],0)[0][0]['rule']=='restricted_zone'

def test_demo(tmp_path):
    source=tmp_path/'demo.mp4'; make_demo(source); s,events=run_video(source,tmp_path/'out',demo=True)
    assert s['frames']==60 and s['unique_track_ids']==2 and s['mode']=='simulated'
    assert sum(e['rule']=='helmet_not_detected' for e in events)==1
    assert any(e['rule']=='restricted_zone' for e in events)
    assert all((tmp_path/'out'/e['image']).exists() for e in events)
    cap=cv2.VideoCapture(str(tmp_path/'out'/'annotated.mp4')); assert cap.read()[0]; cap.release()
