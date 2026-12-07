import json,re,numpy as np,pandas as pd
from scipy.stats import mannwhitneyu,spearmanr
from sklearn.metrics import roc_auc_score
P=json.load(open("work/ext/preds.json")); g=pd.read_csv("results/per_image_with_scan_id.csv"); g["key"]=g.image.str.replace(".jpg","",regex=False)
rows=[]
for p,v in P.items():
    k=re.match(r"(image\d+)_jpg",p.split("/")[-1]).group(1); c=np.array(v["conf"]); b=np.array(v["xyxy"]).reshape(-1,4); m=c>=0.5
    d=np.sqrt((b[m,2]-b[m,0])*(b[m,3]-b[m,1])); rows.append(dict(key=k,pred_n=int(m.sum()),pred_med_d=np.median(d) if m.sum() else np.nan,pred_max_d=d.max() if m.sum() else np.nan))
d=pd.DataFrame(rows).merge(g[["key","split","group","num_follicles","median_diameter_px","scan_id"]],on="key"); d.to_csv("work/ext/ext_per_image.csv",index=False)
print(len(d),d.group.value_counts().to_dict())
print("Spearman pred vs GT follicle count (image level): %.3f"%spearmanr(d.pred_n,d.num_follicles)[0])
y=(d.group=="PCOS").astype(int)
for lab,col in (("pred count","pred_n"),("GT count","num_follicles")): print("image-level AUC",lab,round(roc_auc_score(y,d[col]),3))
s=d.groupby("scan_id").agg(group=("group","first"),pred_n=("pred_n","mean"),gt_n=("num_follicles","mean"),k=("key","count")).reset_index()
print("scans",len(s),s.group.value_counts().to_dict())
ys=(s.group=="PCOS").astype(int)
for lab,col in (("pred count","pred_n"),("GT count","gt_n")):
    u,p=mannwhitneyu(s[s.group=="PCOS"][col],s[s.group!="PCOS"][col]); print(f"scan-level {lab}: AUC={roc_auc_score(ys,s[col]):.3f} p={p:.4f} medPCOS={s[s.group=='PCOS'][col].median():.1f} medCtrl={s[s.group!='PCOS'][col].median():.1f}")
print(s.sort_values("group").to_string())
