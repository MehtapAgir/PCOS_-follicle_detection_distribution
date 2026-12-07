import os,glob,json,sys,numpy as np,warnings; warnings.filterwarnings("ignore")
from PIL import Image
from rfdetr import RFDETRSmall
m=RFDETRSmall(pretrain_weights="weights/frontiers_rfdetr_small_weights.pt",num_classes=1)
out={}
ps=sorted(glob.glob("work/ext/pcosgen/*/images/*.jpg"))
for p in ps:
    im=Image.open(p).convert("RGB"); d=m.predict(im,threshold=0.05)
    out[p]=dict(split=p.split("/")[-3],W=im.width,H=im.height,xyxy=d.xyxy.tolist(),conf=d.confidence.tolist())
json.dump(out,open("work/ext/preds.json","w")); print(len(out),"images;", sum(len(v["conf"]) for v in out.values()),"detections >=0.05")
