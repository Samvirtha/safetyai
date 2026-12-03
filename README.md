# SafeSight AI
Industrial safety monitoring research prototype. Python, OpenCV, YOLO, ByteTrack, Gemini and Streamlit.

## Run on macOS / Linux
Install Python 3.11, then open a terminal in this folder:
```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m streamlit run app.py
```
On Windows use `py -3.11 -m venv .venv` and `.venv\Scripts\activate` instead. Open the local URL printed by Streamlit. Select Simulated demo and Run analysis to exercise the workflow without weights or API keys. The demo is synthetic, not computer vision inference.

## Real detection
Obtain a licensed YOLO-format dataset with bounding boxes for person, helmet and vest. Use separate scenes for train, validation and test; include workers without PPE and difficult lighting. Dataset and trained weights are not included. Example data.yaml (replace path):
```yaml
path: /absolute/path/to/dataset
train: images/train
val: images/val
test: images/test
names: [person, helmet, vest]
```
Train (downloads base weights; internet required):
```sh
python train.py --data /absolute/path/to/data.yaml --epochs 30 --device cpu
```
Use `--device 0` on a supported CUDA GPU or `--device mps` on supported Apple Silicon. Training on a GPU is recommended. Set the app weights path to `runs/detect/ppe/weights/best.pt`, select Trained PPE model, upload a video, adjust the rectangular restricted zone and run. Generic COCO weights do not detect helmets or vests and are rejected. The detector must use supported class names (see engine.py). Check dataset and Ultralytics licensing before distribution.

## Gemini
Get a key from https://aistudio.google.com/ and enter it in the results section, or set GEMINI_API_KEY in your environment. Choose an available Gemini model supporting images. Only send incident images with permission. The app sends the selected image and structured event to Google after explicit consent. No key is required for the demo. Reports are advisory and may be incorrect.

## Evaluation
```sh
python evaluate.py --data /absolute/path/to/data.yaml --weights runs/detect/ppe/weights/best.pt --device cpu
python -m pytest -q
```
For comparison train a second model with `--model yolo11s.pt` after copying the first best.pt to a separate path (training reuses the output directory). Evaluate both weights together on the same held-out test set. Record precision, recall, mAP50, mAP50-95 and inference time; do not report simulated results as model metrics. Measure incident-level false alarms and missed events on manually annotated videos separately.

## Architecture
Video -> OpenCV -> YOLO + ByteTrack -> PPE association and zone rules -> temporal confirmation -> incident screenshots / CSV / JSON -> Streamlit -> optional Gemini review.

## Limitations
Missing PPE detections are suspected violations, not proof. Occlusion, overlap, camera angle and tracking ID switches can cause errors. The heuristic assigns PPE to the nearest eligible person and uses the bottom center of the worker box for zone checks. A new event is emitted after a confirmed violation; clearance requires consecutive good observations. Track IDs are not identities. Processing FPS includes video processing and disk writes. The app processes uploaded files, not live CCTV. Temporary files are stored locally in the OS temp directory; remove them after use. MP4 output uses OpenCV mp4v and can be downloaded; browser playback support varies. No production safety validation. Never use as the sole safety control.

## Verification in build environment
Three automated tests passed: temporal confirmation/rearming, zone detection, and synthetic video processing including evidence images and readable output video. Python compilation passed. Streamlit, Ultralytics and real Gemini calls were not available for end-to-end verification in the build environment. No trained accuracy is claimed.
