import glob,json,warnings; warnings.filterwarnings("ignore")
from PIL import Image
from rfdetr import RFDETRSmall
m=RFDETRSmall(pretrain_weights="weights/frontiers_rfdetr_small_weights.pt",num_classes=1)
out={}
for p in sorted(glob.glob("work/ext/fr/test/images/*.jpg")):
    im=Image.open(p).convert("RGB"); d=m.predict(im,threshold=0.05); out[p]=dict(split="test",W=im.width,H=im.height,xyxy=d.xyxy.tolist(),conf=d.confidence.tolist())
json.dump(out,open("work/ext/preds_fr_test.json","w")); print(len(out))
