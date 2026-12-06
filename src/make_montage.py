import cv2, numpy as np
from pathlib import Path

d = Path("data/interim/class_crops")

def montage(ids, name, cols=2):
    tiles = [cv2.imread(str(d / f"class_{i:02d}.jpg")) for i in ids]
    blank = np.zeros_like(tiles[0])
    while len(tiles) % cols:
        tiles.append(blank)
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    cv2.imwrite(str(d / name), np.vstack(rows))

montage([0, 1, 2, 3, 4, 11, 12], "head_and_lips.jpg")
montage([5, 6, 7, 8, 9, 10], "eyes.jpg")
print("Saved head_and_lips.jpg and eyes.jpg in", d)
