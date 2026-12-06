import re
import pandas as pd
from pathlib import Path
from collections import Counter

HEAD = {0: "left", 1: "down", 2: "up", 3: "center", 4: "right"}
EYE = {5: "left", 6: "down", 7: "up", 8: "center", 9: "right", 10: "closed"}
MOUTH = {11: "closed", 12: "open"}
OFF_GAZE = {"left", "right", "up", "down"}

def num(p):
    return int(re.search(r"(\d+)", p.name).group(1))

rows = []
root = Path("data/interim/scenarios")
for scn in sorted((d for d in root.iterdir() if d.is_dir()), key=num):
    for i, txt in enumerate(sorted(scn.glob("*.txt"))):
        ids = [int(l.split()[0]) for l in txt.read_text().splitlines() if len(l.split()) == 5]
        head = [HEAD[c] for c in ids if c in HEAD]
        eye = [EYE[c] for c in ids if c in EYE]
        mouth = [MOUTH[c] for c in ids if c in MOUTH]
        h = Counter(head).most_common(1)[0][0] if head else None
        e = Counter(eye).most_common(1)[0][0] if eye else None
        m = Counter(mouth).most_common(1)[0][0] if mouth else None
        flagged = int((h is not None and h != "center") or (e in OFF_GAZE))
        rows.append(dict(scenario=num(scn), idx=i, file=txt.stem,
                         head=h, eye=e, mouth=m, flagged=flagged))

df = pd.DataFrame(rows)
df.to_csv("data/interim/frame_labels.csv", index=False)
print(len(df), "frames")
print("Flagged share:", round(df.flagged.mean(), 3))
print(df.head_state if False else df["head"].value_counts(dropna=False))
print(df["eye"].value_counts(dropna=False))
print(df.groupby("scenario").flagged.mean().round(2).to_string())
