"""Copy just the ten original JPEGs into a private cache for quick checks."""
import csv
import hashlib
from pathlib import Path
import tarfile

root = Path(__file__).resolve().parents[1]
archive = root.parent / "imagenette_eda/data/imagenette2.tgz"
dest = root.parent / "small_check"
with (root / "manifests/small_check.csv").open() as f:
    images = {"imagenette2/" + row["path"]: row for row in csv.DictReader(f)}

# Read the compressed archive once. Do not extract the other 13,384 files.
with tarfile.open(archive, "r|gz") as data:
    for member in data:
        if member.name not in images:
            continue
        row = images.pop(member.name)
        if not member.isfile():
            raise ValueError(member.name)
        jpeg = data.extractfile(member).read()
        if hashlib.sha256(jpeg).hexdigest() != row["sha256"]:
            raise ValueError("Image hash mismatch: " + row["path"])
        path = dest / row["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(jpeg)
        if not images:
            break
if images:
    raise ValueError(f"Missing images: {list(images)}")
print("Verified ten original images")
