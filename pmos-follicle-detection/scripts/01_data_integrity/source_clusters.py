"""Group images that come from the same source scan, robust to crop / zoom / flip / small rotation.
SIFT + ratio test + RANSAC partial-affine (rotation+uniform scale+translation)."""
import os, re, glob, sys, itertools
import numpy as np, cv2, pandas as pd
from multiprocessing import Pool

BASE = "data/pcosgen_roboflow_export"
OUT = sys.argv[1]; LO, HI = int(sys.argv[2]), int(sys.argv[3])
MIN_INL = 15
paths = sorted(glob.glob(BASE + "/*/images/*.jpg"))
names = [re.match(r"(image\d+)", os.path.basename(p)).group(1) + ".jpg" for p in paths]
splits = [p.split("/")[-3] for p in paths]
sift = cv2.SIFT_create(nfeatures=400)
clahe = cv2.createCLAHE(2.0, (8, 8))
D, K, DF, KF = [], [], [], []
for p in paths:
    g = clahe.apply(cv2.imread(p, cv2.IMREAD_GRAYSCALE))
    k, d = sift.detectAndCompute(g, None); D.append(d); K.append(np.float32([x.pt for x in k]))
    gf = cv2.flip(g, 1)
    k2, d2 = sift.detectAndCompute(gf, None); DF.append(d2); KF.append(np.float32([x.pt for x in k2]))
bf = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=32))

def match(da, ka, db, kb):
    if da is None or db is None or len(da) < 8 or len(db) < 8: return 0, 1.0
    m = bf.knnMatch(da, db, k=2)
    good = [a for a, b in (x for x in m if len(x) == 2) if a.distance < 0.75 * b.distance]
    if len(good) < 8: return 0, 1.0
    src = ka[[g.queryIdx for g in good]]; dst = kb[[g.trainIdx for g in good]]
    M, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=4.0)
    if M is None: return 0, 1.0
    return int(inl.sum()), float(np.sqrt(abs(np.linalg.det(M[:, :2]))))

def work(i):
    res = []
    for j in range(i + 1, len(paths)):
        a, sa = match(D[i], K[i], D[j], K[j])
        b, sb = match(D[i], K[i], DF[j], KF[j])
        n, s, fl = (a, sa, 0) if a >= b else (b, sb, 1)
        if n >= MIN_INL: res.append((i, j, n, s, fl))
    return res

if __name__ == "__main__":
    with Pool(os.cpu_count()) as pool:
        pairs = [r for rs in pool.imap_unordered(work, range(LO, min(HI, len(paths))), chunksize=1) for r in rs]
    pd.DataFrame([(names[i], names[j], n, s, fl) for i, j, n, s, fl in pairs],
                 columns=["a", "b", "inliers", "scale_b_over_a", "flipped"]).to_csv(f"{OUT}/source_match_pairs_{LO}_{HI}.csv", index=False)
    print("accepted pairs:", len(pairs))
