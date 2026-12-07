import os,re,glob,cv2,numpy as np,pandas as pd
from scipy.stats import mannwhitneyu
B="./";E=B+"frontiers_export_v1/";R="results/"
man=pd.read_csv(R+"frontiers_split_manifest.csv"); man["key"]=man.image.str.split("/").str[1].str.replace(".jpg","",regex=False)
cal=pd.read_csv(R+"ruler_calibration_auto.csv"); cal["key"]=cal.image.str.split("/").str[1].str.replace(".jpg","",regex=False)
cal=cal.set_index("key").px_per_cm.to_dict()
rows=[];present=set()
for sp in ("train","valid","test"):
    for lf in sorted(glob.glob(E+sp+"/labels/*.txt")):
        key=re.sub(r"_jpg\.rf\..*","",os.path.basename(lf)); present.add(key)
        m=man[man.key==key].iloc[0]; img=[p for p in glob.glob(B+"frontiers_ovarian/*/"+key+".jpg")][0]; H,W=cv2.imread(img,0).shape
        L=[l.split() for l in open(lf).read().strip().splitlines() if l.strip()]
        ppc=cal.get(key,np.nan)
        if not L: rows.append(dict(key=key,cls=m["class"],group=m.group,scan=m.scan_group,split=sp,w=np.nan,h=np.nan,diam_px=np.nan,ppc=ppc,n=0)); 
        for l in L:
            if len(l)!=5: continue   # polygon rows would be len>5
            _,x,y,w,h=map(float,l); bw,bh=w*W,h*H
            rows.append(dict(key=key,cls=m["class"],group=m.group,scan=m.scan_group,split=sp,w=bw,h=bh,diam_px=np.sqrt(bw*bh),ppc=ppc,n=1))
f=pd.DataFrame(rows); f["diam_mm"]=f.diam_px/f.ppc*10
f["aspect"]=np.maximum(f.w,f.h)/np.minimum(f.w,f.h)
f.to_csv(R+"frontiers_follicles_per_box.csv",index=False)
missing=sorted(set(man.key)-present); print("images missing from export:",missing)
img=f.groupby(["key","cls","group","scan","split","ppc"],dropna=False).agg(n_follicles=("n","sum"),med_diam_px=("diam_px","median"),max_diam_px=("diam_px","max"),med_diam_mm=("diam_mm","median")).reset_index()
img.to_csv(R+"frontiers_per_image.csv",index=False)
print(img.groupby("cls").agg(n_img=("key","count"),count_med=("n_follicles","median"),count_mean=("n_follicles","mean"),zero=("n_follicles",lambda s:(s==0).sum()),med_diam_px=("med_diam_px","median")).round(2))
# scan-level aggregation (near-duplicate pairs averaged)
sc=img.groupby(["scan","cls","group"]).agg(n=("n_follicles","mean"),d=("med_diam_px","mean"),dm=("med_diam_mm","mean"),mx=("max_diam_px","mean")).reset_index()
def cmp(a,b,col,label):
    x=sc[sc.cls.isin(a)][col].dropna().values; y=sc[sc.cls.isin(b)][col].dropna().values
    u,p=mannwhitneyu(x,y,alternative="two-sided"); r=2*u/(len(x)*len(y))-1   # +ve = first group larger
    rng=np.random.default_rng(0); bs=[np.median(rng.choice(x,len(x)))-np.median(rng.choice(y,len(y))) for _ in range(5000)]
    return dict(comparison=label,outcome=col,n_pcos=len(x),n_ctrl=len(y),med_pcos=np.median(x),med_ctrl=np.median(y),diff_ci_lo=np.percentile(bs,2.5),diff_ci_hi=np.percentile(bs,97.5),U=u,p=p,rank_biserial=r)
res=[]
for lab,ctrl in (("PCO vs all controls",["Normal","Dominant_Follicle"]),("PCO vs Normal",["Normal"]),("PCO vs Dominant_Follicle",["Dominant_Follicle"])):
    for col in ("n","d","mx"): res.append(cmp(["PCO"],ctrl,col,lab))
res=pd.DataFrame(res); 
# BH within outcome family
p=res.p.values; o=np.argsort(p); q=np.empty_like(p); c=0
q[o]=np.minimum.accumulate((p[o]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1]; res["p_BH"]=np.minimum(q,1)
res.round(4).to_csv(R+"frontiers_group_comparison.csv",index=False); print(res.round(4).to_string())
# mm subset
mm=img.dropna(subset=["med_diam_mm"]); print("mm-calibrated images:",mm.groupby("cls").size().to_dict()); print(mm.groupby("cls").med_diam_mm.describe().round(2))
img.to_csv(R+"frontiers_per_image.csv",index=False)
