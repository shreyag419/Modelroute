"""Stage only pinned, trusted Phase 5 inference files."""

import argparse
import hashlib
import os
import re
import tempfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from urllib.parse import urlsplit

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
    install(files, destination)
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
    install(files, destination)


def install(files, destination):
    for name, data in files.items():
        with tempfile.NamedTemporaryFile(dir=destination, delete=False) as stream:
            stream.write(data)
        temp = Path(stream.name)
        temp.chmod(0o644)
        temp.replace(destination / name)


def checked_url(url):
    parsed = urlsplit(url)
    if (
        parsed.scheme != "https"
        or not parsed.hostname
        or parsed.username
        or parsed.password
    ):
        raise ValueError("Expected a trusted HTTPS URL")
    return url


class SecureRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return super().redirect_request(
            req, fp, code, msg, headers, checked_url(newurl)
        )


def ensure(destination=BUNDLE, archive=None, url=None, github_token=None):
    try:
        for name in DIGESTS:
            verified(destination / name)
        return "verified"
    except (FileNotFoundError, ValueError):
        pass
    if archive and Path(archive).is_file():
        restore(archive, destination)
        return "restored"
    if not url:
        raise ValueError("Supply a trusted modelroute-p7.zip or MODELROUTE_BUNDLE_URL")
    request = checked_url(url)
    if github_token:
        parsed = urlsplit(url)
        if (
            parsed.netloc.lower() != "api.github.com"
            or not re.fullmatch(
                r"/repos/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+/releases/assets/[0-9]+",
                parsed.path,
            )
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("Use a GitHub release asset API URL with the bundle token")
        request = urllib.request.Request(
            url, headers={"Accept": "application/octet-stream"}
        )
        # GitHub can redirect to a signed download URL on another host.
        request.add_unredirected_header("Authorization", f"Bearer {github_token}")
    opener = urllib.request.build_opener(SecureRedirect)
    with tempfile.TemporaryFile() as tmp:
        try:
            with opener.open(request, timeout=45) as response:
                while chunk := response.read(1024 * 1024):
                    if tmp.tell() + len(chunk) > 64 * 1024 * 1024:
                        raise ValueError("Oversized download")
                    tmp.write(chunk)
        except urllib.error.HTTPError as error:
            raise ValueError(f"Bundle download failed (HTTP {error.code})") from None
        except (OSError, ValueError):
            raise ValueError(
                "Bundle download failed, check trusted HTTPS source"
            ) from None
        tmp.seek(0)
        restore(tmp, destination)
    return "installed"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--restore", type=Path)
    source.add_argument("--ensure", action="store_true")
    source.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        for name in DIGESTS:
            verified(BUNDLE / name)
        print("Verified locked artifacts")
    elif args.ensure:
        print(
            ensure(
                archive=os.getenv(
                    "BUNDLE_ARCHIVE", ROOT / "artifacts/modelroute-p7.zip"
                ),
                url=os.getenv("MODELROUTE_BUNDLE_URL"),
                github_token=os.getenv("MODELROUTE_BUNDLE_GITHUB_TOKEN"),
            )
        )
    elif args.restore:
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
