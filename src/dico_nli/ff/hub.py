"""Private Hugging Face repo I/O for the final-fit artifacts (huggingface_hub, pinned 0.36.2). The token comes from the HF_TOKEN
environment variable (bot secret); it is never printed, logged or written. Every upload is verified file by file (size, and the
LFS sha256 for large files) and raises on any mismatch: a failed upload fails the job and the session.
"""
from __future__ import annotations

import hashlib
import os
import time
from pathlib import Path

RETRIES = 4


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _api():
    if not os.environ.get("HF_TOKEN"):
        raise SystemExit("HF_TOKEN is not set (manifest secrets: [\"HF_TOKEN\"])")
    from huggingface_hub import HfApi
    return HfApi()


def ensure_private_repo(repo: str, repo_type: str = "model") -> None:
    """Create the repo PRIVATE if missing; refuse to continue if it exists and is public."""
    api = _api()
    api.create_repo(repo, repo_type=repo_type, private=True, exist_ok=True)
    info = api.repo_info(repo, repo_type=repo_type)
    if not getattr(info, "private", False):
        raise SystemExit(f"{repo} is PUBLIC: refusing to upload final-fit artifacts there")


def _verify(api, repo: str, path_in_repo: str, local: Path, files: list[str], repo_type: str) -> None:
    paths = [f"{path_in_repo}/{f}" if path_in_repo else f for f in files]
    info = {x.path: x for x in api.get_paths_info(repo, paths, repo_type=repo_type)}
    for f, p in zip(files, paths):
        x = info.get(p)
        if x is None:
            raise RuntimeError(f"upload verification: {p} missing on {repo}")
        size = (local / f).stat().st_size
        if getattr(x, "size", None) != size:
            raise RuntimeError(f"upload verification: {p} size {getattr(x, 'size', None)} != local {size}")
        lfs = getattr(x, "lfs", None)
        if lfs is not None and getattr(lfs, "sha256", None) and lfs.sha256 != sha256(local / f):
            raise RuntimeError(f"upload verification: {p} sha256 differs")


def upload_dir(local: Path, repo: str, path_in_repo: str, files: list[str], message: str, repo_type: str = "model") -> list[str]:
    """Upload exactly `files` of `local` to `path_in_repo`, then verify them; retries (concurrent commits from the two GPU workers
    can collide). Raises after the last attempt."""
    api = _api()
    missing = [f for f in files if not (Path(local) / f).is_file()]
    if missing:
        raise RuntimeError(f"nothing to upload: {missing} missing in {local}")
    last = None
    for k in range(RETRIES):
        try:
            api.upload_folder(folder_path=str(local), repo_id=repo, repo_type=repo_type, path_in_repo=path_in_repo,
                              allow_patterns=list(files), commit_message=message)
            _verify(api, repo, path_in_repo, Path(local), list(files), repo_type)
            print(f"HF UPLOAD OK {path_in_repo}: {sorted(files)}", flush=True)
            return list(files)
        except Exception as e:  # noqa: BLE001
            last = e
            print(f"HF upload attempt {k + 1}/{RETRIES} for {path_in_repo} failed: {type(e).__name__}: {str(e)[:300]}", flush=True)
            time.sleep(10 * (k + 1))
    raise RuntimeError(f"HF upload of {path_in_repo} failed after {RETRIES} attempts: {type(last).__name__}")


def has_files(repo: str, path_in_repo: str, files: list[str], repo_type: str = "model") -> bool:
    api = _api()
    try:
        info = api.get_paths_info(repo, [f"{path_in_repo}/{f}" for f in files], repo_type=repo_type)
    except Exception:  # noqa: BLE001  (repo or path missing)
        return False
    return len(info) == len(files)


def list_files(repo: str, repo_type: str = "model") -> list[str]:
    return list(_api().list_repo_files(repo, repo_type=repo_type))


def delete_path(repo: str, path_in_repo: str, repo_type: str = "model") -> None:
    try:
        _api().delete_folder(path_in_repo, repo_id=repo, repo_type=repo_type, commit_message=f"remove {path_in_repo}")
    except Exception as e:  # noqa: BLE001  (cleanup only)
        print(f"HF cleanup of {path_in_repo} failed (non-fatal): {type(e).__name__}", flush=True)


def download(repo: str, patterns: list[str], dest: Path, repo_type: str = "model") -> Path:
    _api()
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id=repo, repo_type=repo_type, allow_patterns=patterns, local_dir=str(dest))
    return Path(dest)


def download_dataset(repo: str, dest: Path) -> Path:
    return download(repo, ["*"], dest, repo_type="dataset")


def smoke_roundtrip(repo: str, tag: str, scratch: Path) -> None:
    """Self-smoke: private repo check + upload/verify of a tiny file + removal."""
    ensure_private_repo(repo)
    d = Path(scratch) / "hf_smoke"
    d.mkdir(parents=True, exist_ok=True)
    (d / "ping.txt").write_text(f"{tag} {time.time():.0f}\n")
    upload_dir(d, repo, f"_smoke/{tag}", ["ping.txt"], f"self-smoke {tag}")
    delete_path(repo, f"_smoke/{tag}")
