import json,glob,os,re,numpy as np,pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.metrics import roc_auc_score
P=json.load(open("work/ext/preds.json"))
# manifest (image -> class) from the PCOSGen selection: need the manifest; filenames imageNNNN
def gt(lp,W,H):
    b=[]
    for l in open(lp).read().strip().splitlines():
        t=l.split()
        if len(t)==5: _,x,y,w,h=map(float,t); b.append([(x-w/2)*W,(y-h/2)*H,(x+w/2)*W,(y+h/2)*H])
        elif len(t)>5:
            xy=np.array(t[1:],float).reshape(-1,2)*[W,H]; b.append([xy[:,0].min(),xy[:,1].min(),xy[:,0].max(),xy[:,1].max()])
    return np.array(b).reshape(-1,4)
def iou(a,b):
    ix=np.maximum(0,np.minimum(a[2],b[:,2])-np.maximum(a[0],b[:,0])); iy=np.maximum(0,np.minimum(a[3],b[:,3])-np.maximum(a[1],b[:,1]))
    i=ix*iy; return i/((a[2]-a[0])*(a[3]-a[1])+(b[:,2]-b[:,0])*(b[:,3]-b[:,1])-i+1e-9)
def ap_and_pr(thr_iou,conf_cut=0.5,subset=None):
    recs=[];ngt=0;tp_c=fp_c=fn_c=0
    for p,v in P.items():
        if subset and v["split"] not in subset: continue
        lp=p.replace("/images/","/labels/").rsplit(".",1)[0]+".txt"; G=gt(lp,v["W"],v["H"]); ngt+=len(G)
        o=np.argsort(-np.array(v["conf"])) if v["conf"] else []; used=set(); 
        for i in o:
            b=np.array(v["xyxy"][i]); c=v["conf"][i]; hit=0
            if len(G):
                io=iou(b,G); 
                for j in np.argsort(-io):
                    if io[j]>=thr_iou and j not in used: used.add(j); hit=1; break
            recs.append((c,hit))
        # counts at conf_cut
        used2=set(); 
        for i in o:
            if v["conf"][i]<conf_cut: continue
            b=np.array(v["xyxy"][i]); hit=0
            if len(G):
                io=iou(b,G)
                for j in np.argsort(-io):
                    if io[j]>=thr_iou and j not in used2: used2.add(j); hit=1; break
            tp_c+=hit; fp_c+=1-hit
        fn_c+=len(G)-len(used2)
    r=sorted(recs,key=lambda x:-x[0]); tp=np.cumsum([h for _,h in r]); fp=np.cumsum([1-h for _,h in r]); rec=tp/max(ngt,1); prec=tp/np.maximum(tp+fp,1)
    mrec=np.concatenate([[0],rec,[1]]); mpre=np.concatenate([[0],prec,[0]])
    for i in range(len(mpre)-2,-1,-1): mpre[i]=max(mpre[i],mpre[i+1])
    idx=np.where(mrec[1:]!=mrec[:-1])[0]; ap=float(np.sum((mrec[idx+1]-mrec[idx])*mpre[idx+1]))
    return ap,tp_c/max(tp_c+fp_c,1),tp_c/max(ngt,1),ngt
res={}
for name,ss in (("all 298",None),("test 30",{"test"})):
    ap50,pr,rc,n=ap_and_pr(.5,0.5,ss); aps=[ap_and_pr(t,0.5,ss)[0] for t in np.arange(.5,.96,.05)]
    print(f"{name}: GT boxes={n} AP50={ap50:.3f} AP50:95={np.mean(aps):.3f} P@0.5={pr:.3f} R@0.5={rc:.3f}")
