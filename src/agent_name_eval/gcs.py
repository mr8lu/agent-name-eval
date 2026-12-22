"""Optional Google Cloud Storage directory sync with zero mandatory GCP runtime dependency."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess


class GcsSyncError(RuntimeError):
    """Raised when GCS upload is requested but neither google-cloud-storage nor gcloud is available."""


def parse_gcs_uri(gcs_uri: str) -> tuple[str, str]:
    """Parse `gs://bucket[/optional/prefix]` into `(bucket_name, clean_prefix)`."""
    uri = gcs_uri.strip()
    if not uri.startswith("gs://"):
        raise ValueError(f"Invalid GCS URI '{gcs_uri}': must start with 'gs://'.")
    remainder = uri[len("gs://") :]
    parts = remainder.split("/", 1)
    bucket = parts[0].strip()
    if not bucket:
        raise ValueError(f"Invalid GCS URI '{gcs_uri}': missing bucket name.")
    prefix = parts[1].strip("/") if len(parts) > 1 else ""
    return bucket, prefix


def sync_directory_to_gcs(
    local_dir: str | Path,
    gcs_uri: str,
    *,
    _force_no_sdk: bool = False,
    _which_fn=shutil.which,
    _run_fn=subprocess.run,
) -> list[str]:
    """Upload all files in `local_dir` to `gcs_uri` (gs://bucket/prefix).

    Strategy:
      1. Use `google.cloud.storage` Python client if installed.
      2. Fall back to `gcloud storage cp --recursive` if `gcloud` CLI is on PATH.
      3. Raise a clear `GcsSyncError` with remediation steps if neither is present.
    """
    src = Path(local_dir)
    if not src.exists() or not src.is_dir():
        raise FileNotFoundError(f"Local run directory does not exist: {src}")

    bucket_name, prefix = parse_gcs_uri(gcs_uri)
    files = sorted(p for p in src.rglob("*") if p.is_file())

    if not _force_no_sdk:
        try:
            from google.cloud import storage  # type: ignore[import-not-found]

            client = storage.Client()
            bucket = client.bucket(bucket_name)
            uploaded: list[str] = []
            for fpath in files:
                rel = fpath.relative_to(src).as_posix()
                blob_name = f"{prefix}/{rel}" if prefix else rel
                blob = bucket.blob(blob_name)
                blob.upload_from_filename(str(fpath))
                uploaded.append(f"gs://{bucket_name}/{blob_name}")
            return uploaded
        except ImportError:
            pass

    gcloud_bin = _which_fn("gcloud")
    if gcloud_bin:
        dest_root = f"gs://{bucket_name}/{prefix}" if prefix else f"gs://{bucket_name}"
        uploaded = []
        for fpath in files:
            rel = fpath.relative_to(src).as_posix()
            dest = f"{dest_root}/{rel}"
            proc = _run_fn(
                [gcloud_bin, "storage", "cp", "--quiet", str(fpath), dest],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                err = (proc.stderr or proc.stdout or "").strip()
                raise GcsSyncError(
                    f"`gcloud storage cp` failed with code {proc.returncode}: {err}"
                )
            uploaded.append(dest)
        return uploaded

    raise GcsSyncError(
        f"Cannot sync '{src}' to '{gcs_uri}': neither 'google-cloud-storage' Python extra "
        "(install with `uv pip install 'agent-name-eval[gcp]'`) nor the `gcloud` CLI is available."
    )
