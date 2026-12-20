"""Download public data. Pinned checksums, TLS verification, no automatic account login."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import tempfile
import threading
import time
from urllib.parse import urlsplit

import requests

S3 = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
HF = "https://huggingface.co/buckets/scrollprize/datasets/resolve/ink_9um/labels/aligned-scrollprizeorg-21slices/"
CATALOG = json.loads(Path(__file__).with_name("cases.json").read_text(encoding="utf-8"))
MAIN = ("814", "139", "1667", "pherc1667-w028")
LOCAL = threading.local()


class PublicSession(requests.Session):
    """Treat proxy settings separately from automatic .netrc authentication."""

    def __init__(self):
        super().__init__()
        self.trust_env = False

    def send(self, request, **kwargs):
        # Requests invokes send again for redirects. Re-evaluate proxy exclusions there.
        url = request.url
        target = urlsplit(url)
        if target.scheme != "https" or not target.hostname or target.username is not None:
            raise ValueError("Public downloads require HTTPS without embedded credentials")
        use_env = os.environ.get("VSG_NETWORK_ENV", "0")
        if use_env not in ("0", "1"):
            raise ValueError("VSG_NETWORK_ENV must be 0 or 1")
        if use_env == "1":
            kwargs["proxies"] = requests.utils.get_environ_proxies(url)
            kwargs["verify"] = (os.environ.get("REQUESTS_CA_BUNDLE") or
                                os.environ.get("CURL_CA_BUNDLE") or True)
        else:
            kwargs["proxies"] = {}
            kwargs["verify"] = True
        return super().send(request, **kwargs)


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def files(root, key, *, ct=False):
    """The listed nonzero label chunks and zero fill are a sparse Zarr replica."""
    desc = CATALOG[key]
    case = desc["case"]
    if ct:
        for index, value in desc.get("volume", {}).items():
            yield S3+desc["surface"]+index, root/"ct"/case/index, value
        return
    for kind, entries in desc["annotations"].items():
        folder = case+"/"+case+"_"+kind+".zarr/"
        for index, value in entries.items():
            yield HF+folder+index, root/"zarr"/folder/index, value
    for name, value in desc["xyz"].items():
        yield S3+desc["mesh"]+name, mesh(root, key)/name, value


def mesh(root, key):
    return root/"meshes"/Path(CATALOG[key]["mesh"]).name


def label(root, key, kind):
    case = CATALOG[key]["case"]
    return root/"zarr"/case/(case+"_"+kind+".zarr")


def fetch(job):
    url, dest, required = job
    if (not url.startswith((HF, S3)) or ".." in url.split("/") or len(required) != 64 or
            any(c not in "abcdef0123456789" for c in required)):
        raise ValueError("Invalid source or digest")
    if dest.exists():
        if digest(dest) != required:
            raise OSError(f"Checksum mismatch: {dest}. Use a fresh cache.")
        return
    if not hasattr(LOCAL, "session"):
        LOCAL.session = PublicSession()
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(5):
        partial = None
        try:
            with LOCAL.session.get(url, timeout=(15, 90), stream=True) as resp:
                resp.raise_for_status()
                with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as fp:
                    partial = Path(fp.name)
                    for block in resp.iter_content(2**19):
                        if fp.tell() + len(block) > 80_000_000:
                            raise ValueError(f"Oversize response for {url}")
                        fp.write(block)
            if digest(partial) != required:
                raise ValueError(f"Data have changed or transfer was incomplete: {url}")
            partial.replace(dest)
            return
        except requests.RequestException as exc:
            if attempt == 4:
                raise OSError(f"{type(exc).__name__} reading {url}") from None
            time.sleep(2**attempt)
        finally:
            if partial is not None:
                partial.unlink(missing_ok=True)


def prepare(root, cases, *, download=False, ct=False):
    """Validate all listed inputs and reject extraneous chunks in sparse arrays."""
    need = list(dict.fromkeys([*cases, *(CATALOG[k]["protect"] for k in cases)]))
    jobs = [job for k in need for job in files(root, k)]
    if ct:
        jobs.extend(job for k in cases for job in files(root, k, ct=True))
    for url, dest, required in jobs:
        if not dest.resolve().is_relative_to(root.resolve()) or not url.startswith((HF, S3)):
            raise ValueError("Invalid source or destination")
        if not download and not dest.is_file():
            raise FileNotFoundError(f"{dest} missing. Re-run with --fetch")
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, jobs))
    for k in need:
        for kind, entries in CATALOG[k]["annotations"].items():
            path = label(root, k, kind)
            extra = {p.name for p in (path/"0").iterdir()} - {
                item[2:] for item in entries if item.startswith("0/")}
            if extra:
                raise ValueError(f"Unexpected data in {path}/0. Use a fresh cache.")
    return len(jobs), sum(p.stat().st_size for _, p, _ in jobs)
