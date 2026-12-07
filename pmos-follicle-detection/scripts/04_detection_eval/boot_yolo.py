import json,re,numpy as np,pandas as pd,sys
def gt(lp,W,H):
    b=[]
    for l in open(lp).read().strip().splitlines():
        t=l.split()
        if len(t)==5: _,x,y,w,h=map(float,t); b.append([(x-w/2)*W,(y-h/2)*H,(x+w/2)*W,(y+h/2)*H])
        elif len(t)>5:
            xy=np.array(t[1:],float).reshape(-1,2)*[W,H]; b.append([xy[:,0].min(),xy[:,1].min(),xy[:,0].max(),xy[:,1].max()])
    return np.array(b).reshape(-1,4)
def iou(a,b):
    ix=np.maximum(0,np.minimum(a[2],b[:,2])-np.maximum(a[0],b[:,0])); iy=np.maximum(0,np.minimum(a[3],b[:,3])-np.maximum(a[1],b[:,1])); i=ix*iy
    return i/((a[2]-a[0])*(a[3]-a[1])+(b[:,2]-b[:,0])*(b[:,3]-b[:,1])-i+1e-9)
TH=np.round(np.arange(.5,.96,.05),2)
def per_image(P):
    R=[]
    for p,v in P.items():
        lp=p.replace("/images/","/labels/").rsplit(".",1)[0]+".txt"; G=gt(lp,v["W"],v["H"]); c=np.array(v["conf"]); B=np.array(v["xyxy"]).reshape(-1,4); o=np.argsort(-c) if len(c) else []
        rec=dict(p=p,ngt=len(G),conf=c[o] if len(c) else c,hits={})
        for t in TH:
            used=set(); h=[]
            for i in o:
                hit=0
                if len(G):
                    io=iou(B[i],G)
                    for j in np.argsort(-io):
                        if io[j]>=t and j not in used: used.add(j); hit=1; break
                h.append(hit)
            rec["hits"][t]=np.array(h,int)
        R.append(rec)
    return R
def metrics(R,idx):
    ngt=sum(R[i]["ngt"] for i in idx); out={}
    aps=[]
    for t in TH:
        c=np.concatenate([R[i]["conf"] for i in idx]); h=np.concatenate([R[i]["hits"][t] for i in idx]); o=np.argsort(-c,kind="stable"); h=h[o]
        tp=np.cumsum(h); fp=np.cumsum(1-h); rec=tp/max(ngt,1); prec=tp/np.maximum(tp+fp,1)
        mrec=np.concatenate([[0],rec,[1]]); mpre=np.concatenate([[0],prec,[0]])
        for k in range(len(mpre)-2,-1,-1): mpre[k]=max(mpre[k],mpre[k+1])
        ii=np.where(mrec[1:]!=mrec[:-1])[0]; aps.append(float(np.sum((mrec[ii+1]-mrec[ii])*mpre[ii+1])))
        if t==.5:
            c5=np.concatenate([R[i]["conf"] for i in idx]); h5=np.concatenate([R[i]["hits"][t] for i in idx]); m=c5>=.5
            tpn=h5[m].sum(); fpn=m.sum()-tpn; out["P"]=tpn/max(tpn+fpn,1); out["R"]=tpn/max(ngt,1)
    out["AP50"]=aps[0]; out["AP50:95"]=float(np.mean(aps)); return out
def boot(name,P,clusters=None,n=2000,seed=0):
    R=per_image(P); full=metrics(R,list(range(len(R)))); rng=np.random.default_rng(seed)
    if clusters is None: groups=[[i] for i in range(len(R))]
    else:
        g={}; [g.setdefault(clusters[i],[]).append(i) for i in range(len(R))]; groups=list(g.values())
    B=[]
    for _ in range(n):
        pick=rng.integers(0,len(groups),len(groups)); idx=[i for k in pick for i in groups[k]]; B.append(metrics(R,idx))
    B=pd.DataFrame(B); print(f"\n{name}: {len(R)} images, {sum(r['ngt'] for r in R)} GT boxes, {len(groups)} resampling units")
    rows=[]
    for k in ["AP50","AP50:95","P","R"]:
        lo,hi=np.percentile(B[k],[2.5,97.5]); print(f"  {k:8s} {full[k]:.3f}  95% CI {lo:.3f}-{hi:.3f}"); rows.append(dict(set=name,metric=k,value=full[k],lo=lo,hi=hi))
    return rows
rows=[]
Pf=json.load(open("work/ext/yolo_fr_test.json")); rows+=boot("Frontiers internal test (resample images)",Pf)
Pe=json.load(open("work/ext/yolo_pcosgen.json")); g=pd.read_csv("results/per_image_with_scan_id.csv"); g["key"]=g.image.str.replace(".jpg","",regex=False); sm=dict(zip(g.key,g.scan_id))
keys=[re.match(r"(image\d+)_jpg",p.split("/")[-1]).group(1) for p in Pe]; cl=[sm[k] for k in keys]
rows+=boot("PCOSGen external (resample images)",Pe); rows+=boot("PCOSGen external (resample source scans)",Pe,clusters=cl)
pd.DataFrame(rows).round(4).to_csv("results/detection_metrics_bootstrap_ci_yolov8n.csv",index=False)
