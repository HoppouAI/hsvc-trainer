"""Downloads the base weights from their original pages, nothing is mirrored here."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import time
from typing import Callable, List, NamedTuple, Optional
import urllib.error
import urllib.request

from hsvc_trainer.events import TrainerError

HSVC_REPO = "https://huggingface.co/IAHispano/HSVC-Base-48k_v5_21M/resolve/main"
HSPE_REPO = "https://huggingface.co/IAHispano/HSPE/resolve/main/v1.1.0"
APPLIO_REPO = "https://huggingface.co/IAHispano/Applio/resolve/main/Resources"


class Asset(NamedTuple):
    key: str
    path: str
    url: str
    size: int
    sha256: str


# same folder layout as HSVC, so an existing HSVC model folder can be reused
ASSETS = {
    a.key: a
    for a in (
        Asset("base", "pretrained/HSVC-Base-48k_v5_21M.pth", f"{HSVC_REPO}/HSVC-Base-48k_v5_21M.pth", 87285876,
              "aa37d08b03a6e0ee31852fcae65314fe490428192ed435674ee5dceae5be3763"),
        Asset("disc", "pretrained/HSVC-Base-48k_v5_21M_d.pth", f"{HSVC_REPO}/HSVC-Base-48k_v5_21M_d.pth", 20362091,
              "c463d0f088550739a5851e3f36e841d3004d5f1d2e17d99daa5f0a7fc17c58ce"),
        Asset("embedder", "embedders/spin-v2/pytorch_model.bin", f"{APPLIO_REPO}/embedders/spin-v2/pytorch_model.bin", 378356791,
              "9a9ac0be326057b17607a988be497793817f8274e987cf691a1b61192510f823"),
        Asset("pitch", "predictors/hspe_offline_v1.1.0.onnx", f"{HSPE_REPO}/hspe_offline.onnx", 4492227,
              "82f69f75b8fdaf7ed298efa20b332691d192c2006d76855d542a14fc379bf644"),
    )
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class ModelStore:
    def __init__(self, folder: str):
        self.folder = Path(folder).expanduser().resolve()

    def path(self, key: str) -> Path:
        return self.folder / ASSETS[key].path

    def present(self, key: str) -> bool:
        p = self.path(key)
        return p.is_file() and (not ASSETS[key].size or p.stat().st_size == ASSETS[key].size)

    def missing(self) -> List[Asset]:
        return [a for a in ASSETS.values() if not self.present(a.key)]

    def fetch(self, key: str, progress: Optional[Callable[[int, int], None]] = None) -> str:
        asset, dest = ASSETS[key], self.path(key)
        if self.present(key):
            return str(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + ".part")
        error: Exception | None = None
        for attempt in range(4):
            try:
                self._download(asset, part, progress)
                if asset.sha256 and _sha256(part) != asset.sha256:
                    part.unlink(missing_ok=True)
                    raise RuntimeError("the file arrived damaged")
                os.replace(part, dest)
                return str(dest)
            except Exception as exc:
                error = exc
                time.sleep(min(8, 2**attempt))
        raise TrainerError("download_failed", f"Could not download {asset.url}: {error}")

    @staticmethod
    def _download(asset: Asset, part: Path, progress) -> None:
        have = part.stat().st_size if part.is_file() else 0
        headers = {"User-Agent": "hsvc-trainer"}
        if have:
            headers["Range"] = f"bytes={have}-"
        try:
            resp = urllib.request.urlopen(urllib.request.Request(asset.url, headers=headers), timeout=60)
        except urllib.error.HTTPError as exc:
            # 416 means the part file already holds everything
            if exc.code == 416:
                return
            raise
        with resp:
            if resp.status != 206:
                have = 0
            total = have + int(resp.headers.get("Content-Length") or 0)
            with part.open("ab" if have else "wb") as out:
                while chunk := resp.read(1 << 20):
                    out.write(chunk)
                    have += len(chunk)
                    if progress:
                        progress(have, total)
            if total and have < total:
                raise ConnectionError("the connection dropped")
