import sys, zipfile
from pathlib import Path

src = Path(sys.argv[1])                      # folder holding the 60 scenario folders
out_dir = Path("data/raw/scenarios_zips")
out_dir.mkdir(parents=True, exist_ok=True)

folders = sorted(p for p in src.iterdir() if p.is_dir())
for i, folder in enumerate(folders, 1):
    out = out_dir / f"{folder.name}.zip"
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_STORED) as z:
        for f in sorted(folder.rglob("*")):
            if f.is_file():
                z.write(f, Path(folder.name) / f.relative_to(folder))
    print(f"[{i}/{len(folders)}] {out.name}  {out.stat().st_size/1e6:.1f} MB")
print("Done:", len(folders), "zips")
