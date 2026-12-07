import os, glob, sys, numpy as np, cv2, pandas as pd
from multiprocessing import Pool
A = sorted(glob.glob("frontiers_ovarian/*/*.jpg"))
B = sorted(sum([glob.glob(os.path.expanduser(p)) for p in sys.argv[2:]], []))
sift = cv2.SIFT_create(nfeatures=500); clahe = cv2.createCLAHE(2.0, (8, 8))
def feat(p, strict):
    g = cv2.imread(p, 0)
    if g is None: return (None, None)
    g = clahe.apply(g); h, w = g.shape; m = np.zeros_like(g)
    m[int(.30*h):int(.85*h), int(.10*w):int(.88*w)] = 255 if strict else 255
    k, d = sift.detectAndCompute(g, m); return (d, np.float32([x.pt for x in k]))
FA = [feat(p, 1) for p in A]; FB = [feat(p, 0) for p in B]
bf = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=32))
def match(a, b):
    (da, ka), (db, kb) = a, b
    if da is None or db is None or len(da) < 8 or len(db) < 8: return 0
    m = bf.knnMatch(da, db, k=2); good = [x for x, y in (z for z in m if len(z) == 2) if x.distance < .75*y.distance]
    if len(good) < 8: return 0
    M, inl = cv2.estimateAffinePartial2D(ka[[g.queryIdx for g in good]], kb[[g.trainIdx for g in good]], method=cv2.RANSAC, ransacReprojThreshold=4.0)
    return 0 if M is None else int(inl.sum())
def work(i): return [(os.path.basename(os.path.dirname(A[i]))+"/"+os.path.basename(A[i]), os.path.basename(B[j]), match(FA[i], FB[j])) for j in range(len(B))]
if __name__ == "__main__":
    with Pool(4) as pool: rows = [r for rs in pool.imap_unordered(work, range(len(A)), chunksize=4) for r in rs]
    d = pd.DataFrame(rows, columns=["frontiers", "other", "inliers"]); d = d[d.inliers >= 15]; d.to_csv(sys.argv[1], index=False)
    print(len(B), "targets; pairs>=15:", len(d), "| distinct frontiers imgs:", d.frontiers.nunique(), "| >=40:", (d.inliers >= 40).sum(), d[d.inliers>=40].frontiers.nunique())
