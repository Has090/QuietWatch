import cv2, re
import numpy as np
from pathlib import Path

root = Path("data/interim/scenarios")
dirs = sorted((d for d in root.iterdir() if d.is_dir()),
              key=lambda p: int(re.search(r"(\d+)", p.name).group(1)))
tiles = []
for d in dirs:
    first = sorted(d.glob("*.jpg"))[0]
    img = cv2.resize(cv2.imread(str(first)), (192, 144))
    cv2.putText(img, d.name.replace("Scenario ", "S"), (5, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    tiles.append(img)
while len(tiles) % 10:
    tiles.append(np.zeros_like(tiles[0]))
sheet = np.vstack([np.hstack(tiles[i:i + 10]) for i in range(0, len(tiles), 10)])
cv2.imwrite("data/interim/scenarios_sheet.jpg", sheet)
print("Saved data/interim/scenarios_sheet.jpg")
