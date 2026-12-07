import os,glob,cv2,numpy as np,pandas as pd
D="frontiers_ovarian/";R="results/"
def calib(p):
    g=cv2.imread(p,0); h,w=g.shape; b=(g>120)
    best=None
    for x in list(range(0,int(.2*w)))+list(range(int(.72*w),w-3)):
        side=1 if x<w/2 else -1
        col=b[:,x:x+3].all(1)                      # tick core must be bright in 3 columns
        ys=np.where(col)[0]
        if len(ys)<5: continue
        grp=np.split(ys,np.where(np.diff(ys)>1)[0]+1); cs=np.array([q.mean() for q in grp if len(q)<=5])
        if len(cs)<5: continue
        # length of tick away from the image edge side... measure both directions, take longer
        L=[]
        for c in cs:
            row=b[int(round(c))]; 
            r=0; 
            while x+3+r<w and row[x+3+r] and r<30: r+=1
            l=0
            while x-1-l>=0 and row[x-1-l] and l<30: l+=1
            L.append(3+max(r,l))
        L=np.array(L)
        # regular spacing filter: keep ticks on dominant grid
        d=np.diff(cs); 
        if len(d)<4: continue
        s=np.median(d[(d>12)&(d<160)]) if ((d>12)&(d<160)).any() else None
        if s is None: continue
        on=np.abs((cs-cs[0])/s-np.round((cs-cs[0])/s))<.07
        # score: number of grid-aligned ticks
        n=on.sum()
        if best is None or n>best[0]: best=(n,x,cs[on],L[on])
    return best
rows=[]
for p in sorted(glob.glob(D+"*/*.jpg")):
    name=os.path.relpath(p,D); r=calib(p); rec=dict(image=name,status="no_ruler",px_per_cm=np.nan,n=0,major=np.nan,minor=np.nan,ratio=np.nan,col=np.nan)
    if r and r[0]>=5:
        n,x,cs,L=r; mask=L>=7; rec.update(n=n,col=x)
        if mask.sum()>=3 and (~mask).sum()>=2 :
            M=np.median(np.diff(cs[mask])); m=np.median(np.diff(cs)); ratio=M/m; rec.update(major=M,minor=m,ratio=ratio)
            if abs(ratio-2)<.3: rec.update(px_per_cm=M,status="ok_major1cm")
            elif abs(ratio-5)<.6: rec.update(px_per_cm=M/5,status="ok_major5cm")
            else: rec.update(status="irregular")
        else: rec.update(status="single_length")
    rows.append(rec)
d=pd.DataFrame(rows); d.to_csv(R+"ruler_calibration_auto.csv",index=False)
print(d.status.value_counts().to_string()); ok=d.dropna(subset=["px_per_cm"]); print(ok.px_per_cm.round().value_counts().sort_index().to_string())
