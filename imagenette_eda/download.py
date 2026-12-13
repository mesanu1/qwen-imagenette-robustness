"""Download the original-label, full-size Imagenette v2 release from fastai."""
import hashlib
import json
import os
import tarfile
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(os.environ.get("IMAGENETTE_WORKDIR", Path(__file__).resolve().parent))
DATA = ROOT / "data"
URL = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2.tgz"

def main():
    DATA.mkdir(exist_ok=True)
    archive_dir = Path(os.environ.get("IMAGENETTE_ARCHIVE_DIR", DATA))
    archive_dir.mkdir(parents=True, exist_ok=True)
    archive = archive_dir / "imagenette2.tgz"
    if not archive.exists():
        partial = archive.with_suffix(".tgz.part")
        print(f"Downloading {URL}", flush=True)
        with urllib.request.urlopen(URL, timeout=120) as response, partial.open("wb") as output:
            while chunk := response.read(8 * 1024 * 1024):
                output.write(chunk)
        partial.replace(archive)
    with archive.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    marker = DATA / "extraction_complete.json"
    if not marker.exists():
        print("Extracting archive with Python's data safety filter", flush=True)
        with tarfile.open(archive) as handle:
            handle.extractall(DATA, filter="data")
        marker.write_text(json.dumps({"archive_sha256": digest}, indent=2))
    elif json.loads(marker.read_text())["archive_sha256"] != digest:
        raise RuntimeError("Archive changed after extraction; inspect before proceeding")
    provenance = {"url": URL, "source": "https://github.com/fastai/imagenette",
                  "release": "imagenette2", "variant": "full-size", "labels": "original folder labels",
                  "archive_bytes": archive.stat().st_size, "archive_sha256": digest,
                  "checked_utc": datetime.now(timezone.utc).isoformat(),
                  "checksum_note": "Locally computed fingerprint; not an independently published checksum."}
    (DATA / "provenance.json").write_text(json.dumps(provenance, indent=2))
    print(json.dumps(provenance, indent=2), flush=True)

if __name__ == "__main__":
    main()
