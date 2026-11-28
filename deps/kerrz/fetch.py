"""Fetch the two pinned GPL-3.0 source packages used by the elliptic solver."""
import hashlib
import io
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tarfile

PACKAGES = {
    "kerrz": ("21a696362d75a45f92d8bd29ee673e92fff4ce8c",
              "af53209df02b22bdfe80bd57a01bec8d31c1035fbd8c9f0f81a70f29a425dd41"),
    "zad": ("19a78072f6694587dc07aa6dbcfc1c75ddd99fd9",
            "c5079dd108a0c1c0e625db9bb7aa1cec6046f6a5d1e781b88276ff23d615b94e"),
}

for name, (commit, digest) in PACKAGES.items():
    url = f"https://git.sr.ht/~fjebaker/{name}/archive/{commit}.tar.gz"
    archive = subprocess.check_output(["curl", "-fsSL", "--retry", "3", url])
    if hashlib.sha256(archive).hexdigest() != digest:
        sys.exit(f"{name}: archive differs from the pinned SHA-256")
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as files:
        for entry in files:
            parts = PurePosixPath(entry.name).parts
            if not entry.isfile() or not parts or parts[0] != f"{name}-{commit}" or ".." in parts:
                continue
            if parts[1:] != ("LICENSE",) and not (len(parts) > 2 and parts[1] == "src"):
                continue
            out = Path(sys.argv[1], name, *parts[1:])
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(files.extractfile(entry).read())
