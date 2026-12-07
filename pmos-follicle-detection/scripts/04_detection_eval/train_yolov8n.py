from ultralytics import YOLO
m=YOLO("yolov8n.pt")
m.train(data="work/ext/fr/data_abs.yaml",epochs=60,patience=15,imgsz=512,batch=16,workers=2,device="cpu",seed=0,project="work/runs",name="yolov8n_frontiers",exist_ok=True,plots=False,verbose=False,fliplr=0.5,flipud=0.0)
