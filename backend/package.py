"""Stage only pinned, trusted Phase 5 inference files."""

import argparse
import hashlib
import os
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = Path(os.getenv("MODEL_DIR", ROOT / "artifacts/serving"))
DIGESTS = {
    "estimators.joblib": "3808f3bf842b6df23d09e018c1fbef770e6a9c25642dbbf97531631855753fd4",
    "calibration.joblib": "c90c2d0745827f63e7ad527811887f613fa8fdde80b9b9cf60c65de6e787754d",
    "metadata.json": "22d364d10f98e94e042ebe00e2e9f60b0db109375d1058e9d53db3088210c390",
    "phase7_locked.json": "e58f5d5fb85902de7aa5cf968f7e394655c0a117791ef780a99b658ca190d04f",
}


def verified(path):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != DIGESTS[path.name]:
        raise ValueError(f"Unexpected digest for {path.name}")
    return data


def stage(source=ROOT / "artifacts/phase5/development", destination=BUNDLE):
    files = {
        name: verified(
            (ROOT / "configs" if name == "phase7_locked.json" else source) / name
        )
        for name in DIGESTS
    }
    destination.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (destination / name).write_bytes(data)
    print("Verified deployment bundle", destination)


def restore(archive, destination=BUNDLE):
    with zipfile.ZipFile(archive) as z:
        if sorted(z.namelist()) != sorted(DIGESTS):
            raise ValueError("Unexpected file inventory")
        files = {}
        for name, expected in DIGESTS.items():
            if z.getinfo(name).file_size > 50_000_000:
                raise ValueError("Oversized artifact")
            files[name] = z.read(name)
            if hashlib.sha256(files[name]).hexdigest() != expected:
                raise ValueError(f"Unexpected digest for {name}")
    destination.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (destination / name).write_bytes(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--restore", type=Path)
    args = parser.parse_args()
    if args.restore:
        restore(args.restore)
    else:
        stage()
        archive = BUNDLE.parent / "modelroute-p7.zip"
        with zipfile.ZipFile(archive, "w") as z:
            for name in DIGESTS:
                z.writestr(
                    zipfile.ZipInfo(name),
                    verified(BUNDLE / name),
                    compress_type=zipfile.ZIP_DEFLATED,
                )
        print("Portable bundle", archive)
