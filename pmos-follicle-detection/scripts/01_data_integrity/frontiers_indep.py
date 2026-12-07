import os, glob, sys
import numpy as np, cv2, pandas as pd
from multiprocessing import Pool
D = "frontiers_ovarian"
paths = sorted(glob.glob(D + "/*/*.jpg")); names = [p.split("/")[-2] + "/" + os.path.basename(p) for p in paths]
sift = cv2.SIFT_create(nfeatures=500); clahe = cv2.createCLAHE(2.0, (8, 8))
F = []
for p in paths:
    g = clahe.apply(cv2.imread(p, 0)); h, w = g.shape
    m = np.zeros_like(g); m[int(.20 * h):int(.85 * h), int(.08 * w):int(.90 * w)] = 255   # ultrasound ROI only (no ruler/icons/text)
    k, d = sift.detectAndCompute(g, m); F.append((d, np.float32([x.pt for x in k])))
bf = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=32))
def match(a, b):
    (da, ka), (db, kb) = a, b
    if da is None or db is None or len(da) < 8 or len(db) < 8: return 0
    m = bf.knnMatch(da, db, k=2)
    good = [x for x, y in (z for z in m if len(z) == 2) if x.distance < 0.75 * y.distance]
    if len(good) < 8: return 0
    M, inl = cv2.estimateAffinePartial2D(ka[[g.queryIdx for g in good]], kb[[g.trainIdx for g in good]], method=cv2.RANSAC, ransacReprojThreshold=4.0)
    return 0 if M is None else int(inl.sum())
def work(i): return [(i, j, match(F[i], F[j])) for j in range(i + 1, len(paths))]
if __name__ == "__main__":
    with Pool(4) as pool: rows = [r for rs in pool.imap_unordered(work, range(len(paths)), chunksize=2) for r in rs]
    d = pd.DataFrame([(names[i], names[j], n) for i, j, n in rows], columns=["a", "b", "inliers"]); d = d[d.inliers >= 10]
    d.to_csv(sys.argv[1], index=False)
    print("images", len(paths), "| pairs with >=10 inliers:", len(d)); print(np.histogram(d.inliers, bins=[10, 15, 20, 25, 40, 80, 1000])[0].tolist())
    for th in (15, 20, 25, 40):
        q = d[d.inliers >= th]; par = {}
        def f(x):
            par.setdefault(x, x)
            while par[x] != x: par[x] = par[par[x]]; x = par[x]
            return x
        for a, b in zip(q.a, q.b): par[f(a)] = f(b)
        allr = {n: f(n) for n in names}; import collections
        sz = collections.Counter(allr.values()); multi = [v for v in sz.values() if v > 1]
        print(f"thr>={th}: images in multi-image groups={sum(multi)}, groups={len(multi)}, largest={max(multi) if multi else 1}")
