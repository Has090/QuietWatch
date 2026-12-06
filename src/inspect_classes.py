import cv2, random
import numpy as np
import pandas as pd
from pathlib import Path

random.seed(0)
root = Path("data/interim/scenarios")
out = Path("data/interim/class_crops")
out.mkdir(parents=True, exist_ok=True)

rows = []
for txt in root.rglob("*.txt"):
    for line in txt.read_text().splitlines():
        p = line.split()
        if len(p) == 5:
            rows.append((int(p[0]), str(txt), *map(float, p[1:])))
df = pd.DataFrame(rows, columns=["cls", "file", "xc", "yc", "w", "h"])

stats = df.groupby("cls").agg(
    n=("cls", "size"), xc=("xc", "mean"), yc=("yc", "mean"),
    w=("w", "mean"), h=("h", "mean")).round(3)
print(stats)
stats.to_csv("data/interim/class_stats.csv")

def crop(r):
    img = cv2.imread(str(Path(r.file).with_suffix(".jpg")))
    if img is None:
        return np.zeros((96, 96, 3), np.uint8)
    H, W = img.shape[:2]
    pw, ph = r.w * W * 0.4, r.h * H * 0.4
    x1 = int(max(r.xc * W - r.w * W / 2 - pw, 0))
    x2 = int(min(r.xc * W + r.w * W / 2 + pw, W))
    y1 = int(max(r.yc * H - r.h * H / 2 - ph, 0))
    y2 = int(min(r.yc * H + r.h * H / 2 + ph, H))
    c = img[y1:y2, x1:x2]
    return cv2.resize(c, (96, 96)) if c.size else np.zeros((96, 96, 3), np.uint8)

for c in sorted(df.cls.unique()):
    sub = df[df.cls == c]
    pick = sub.sample(min(12, len(sub)), random_state=0)
    tiles = [crop(r) for r in pick.itertuples()]
    while len(tiles) < 12:
        tiles.append(np.zeros((96, 96, 3), np.uint8))
    grid = np.vstack([np.hstack(tiles[i:i + 4]) for i in (0, 4, 8)])
    cv2.putText(grid, f"class {c}", (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    cv2.imwrite(str(out / f"class_{c:02d}.jpg"), grid)
print("Saved grids to", out)
