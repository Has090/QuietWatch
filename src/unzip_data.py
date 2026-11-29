import zipfile
from pathlib import Path

zip_dir = Path("data/raw/scenarios_zips")
out_dir = Path("data/interim/scenarios")
out_dir.mkdir(parents=True, exist_ok=True)

for z in sorted(zip_dir.glob("*.zip")):
    with zipfile.ZipFile(z) as zf:
        zf.extractall(out_dir)
    print("Extracted", z.name)
