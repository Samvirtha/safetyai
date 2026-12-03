import os, tempfile, json
from pathlib import Path
import streamlit as st
from pipeline import run_video, make_demo
from reporting import analyze
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")
st.set_page_config(page_title='SafeSight AI',layout='wide')
st.title('SafeSight AI | Industrial safety review')
st.caption('Research prototype — alerts require human verification. Not a certified safety system.')
mode=st.sidebar.radio('Mode',['Simulated demo','Trained PPE model'])
weights=st.sidebar.text_input('Local model weights path','runs/detect/ppe/weights/best.pt')
confidence=st.sidebar.slider('Confidence',.1,.9,.35)
confirm=st.sidebar.slider('Consecutive frames to confirm',1,15,3)
x=st.sidebar.slider('Zone horizontal bounds',0.0,1.0,(.35,.65)); y=st.sidebar.slider('Zone vertical bounds',0.0,1.0,(.4,.95))
zone=[(x[0],y[0]),(x[1],y[0]),(x[1],y[1]),(x[0],y[1])]
upload=st.file_uploader('Upload MP4 or AVI',type=['mp4','avi']) if mode!='Simulated demo' else None
if mode=='Simulated demo': st.info('Synthetic video and scripted detections; no model inference or accuracy claim.')
if st.button('Run analysis'):
    if mode!='Simulated demo' and upload is None: st.error('Upload a video first.')
    else:
        folder=Path(tempfile.mkdtemp(prefix='safesight_')); source=folder/'input.mp4'
        try:
            if upload: source=folder/('input'+Path(upload.name).suffix); source.write_bytes(upload.getvalue())
            else: make_demo(source)
            bar=st.progress(0); preview=st.empty()
            def progress(i,total,frame):
                bar.progress(min(1,i/max(1,total))); preview.image(frame,channels='BGR')
            summary,events=run_video(source,folder/'results',weights,mode=='Simulated demo',zone,confirm,confidence,progress)
            bar.progress(1); st.session_state['result']=(folder/'results',summary,events)
        except Exception as e: st.error(str(e))
if 'result' in st.session_state:
    folder,summary,events=st.session_state['result']; st.subheader('Results — '+summary['mode'])
    cols=st.columns(4)
    for col,key in zip(cols,['unique_track_ids','flagged_track_ids','events','processing_fps']): col.metric(key.replace('_',' ').title(),summary[key])
    st.dataframe(events); st.download_button('Download CSV',(folder/'events.csv').read_bytes(),'events.csv'); st.download_button('Download annotated MP4',(folder/'annotated.mp4').read_bytes(),'annotated.mp4')
    if events:
        idx=st.selectbox('Incident evidence',range(len(events)),format_func=lambda i:f'{events[i]["time_seconds"]}s — {events[i]["rule"]}')
        event=events[idx]; image=folder/event['image']; st.image(str(image))
        if summary['mode']=='model':
            st.info('This will use the Google Gemini API to analyze the image and generate a visual incident review.')
            key = st.text_input(
    "Gemini API key",
    value=os.getenv("GEMINI_API_KEY", ""),
    type="password"
)
            model = st.text_input("Gemini model", "gemini-2.5-flash")
            consent=st.checkbox('I have permission to send this image to Google Gemini')
            if st.button('Generate visual incident review',disabled=not consent):
                try: st.write(analyze(key,model,event,image))
                except Exception as e: st.error(str(e))
