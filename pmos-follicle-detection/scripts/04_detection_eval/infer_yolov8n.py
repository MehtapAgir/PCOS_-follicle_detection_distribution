import glob,json
from ultralytics import YOLO
m=YOLO("work/runs/yolov8n_frontiers/weights/best.pt")
def run(pat,out):
    D={}
    for p in sorted(glob.glob(pat)):
        r=m.predict(p,conf=0.05,imgsz=512,device="cpu",verbose=False)[0]; b=r.boxes
        D[p]=dict(split=p.split("/")[-3],W=r.orig_shape[1],H=r.orig_shape[0],xyxy=b.xyxy.tolist(),conf=b.conf.tolist())
    json.dump(D,open(out,"w")); print(out,len(D))
run("work/ext/fr/test/images/*.jpg","work/ext/yolo_fr_test.json")
run("work/ext/pcosgen/*/images/*.jpg","work/ext/yolo_pcosgen.json")
