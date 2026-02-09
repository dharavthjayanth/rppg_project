import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
import mimetypes
from typing import Optional

import boto3

AWS_REGION = os.getenv("AWS_REGION", "ap-south-1")
S3_BUCKET_NAME = os.getenv("S3_BUCKET_NAME", "")

_session = boto3.session.Session(
    aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
    aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
    region_name=AWS_REGION,
)

s3 = _session.client("s3")


def _require_bucket() -> None:
    if not S3_BUCKET_NAME:
        raise RuntimeError("S3_BUCKET_NAME is missing. Set it in your environment (.env).")


def s3_put_json(key: str, data: Dict[str, Any]) -> None:
    """Upload a JSON object to S3."""
    _require_bucket()
    body = json.dumps(data, indent=2).encode("utf-8")
    s3.put_object(
        Bucket=S3_BUCKET_NAME,
        Key=key,
        Body=body,
        ContentType="application/json",
    )


def s3_get_json(key: str) -> Dict[str, Any]:
    """Download and parse a JSON object from S3."""
    _require_bucket()
    resp = s3.get_object(Bucket=S3_BUCKET_NAME, Key=key)
    raw = resp["Body"].read().decode("utf-8")
    return json.loads(raw)


def s3_put_file(key: str, local_path: str, content_type: Optional[str] = None) -> None:
    """Upload a local file to S3."""
    _require_bucket()
    extra = {}
    if content_type:
        extra["ContentType"] = content_type
    s3.upload_file(local_path, S3_BUCKET_NAME, key, ExtraArgs=extra)


def build_session_prefix(user_id: str, session_id: str) -> str:
    """
    Folder structure:
      users/<user_id>/sessions/<session_id>/
    """
    return f"users/{user_id}/sessions/{session_id}/"


def now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def list_user_sessions(user_id: str, limit: int = 10) -> List[Dict[str, Any]]:
    """
    Lists sessions by reading each session's summary.json and sorting by timestamp.
    Works great for competition scale.
    """
    _require_bucket()

    base_prefix = f"users/{user_id}/sessions/"
    paginator = s3.get_paginator("list_objects_v2")
    sessions: List[Dict[str, Any]] = []

    # We list objects and look for 'summary.json' files
    for page in paginator.paginate(Bucket=S3_BUCKET_NAME, Prefix=base_prefix):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if key.endswith("/summary.json"):
                try:
                    summary = s3_get_json(key)
                    summary["_summary_key"] = key
                    sessions.append(summary)
                except Exception:
                    # skip broken summaries
                    continue

    # Sort by timestamp (fallback to empty string)
    sessions.sort(key=lambda x: x.get("timestamp_utc", ""), reverse=True)
    return sessions[:limit]

def s3_presign_get(key: str, expires_seconds: int = 300, response_content_disposition: Optional[str] = None) -> str:
    """
    Create a presigned GET URL for a private S3 object.
    expires_seconds: 5 minutes default
    response_content_disposition:
      - inline (open in browser)
      - attachment (force download)
    """
    _require_bucket()

    params = {"Bucket": S3_BUCKET_NAME, "Key": key}

    if response_content_disposition:
        params["ResponseContentDisposition"] = response_content_disposition

    # Optional: set ResponseContentType based on key extension
    ctype, _ = mimetypes.guess_type(key)
    if ctype:
        params["ResponseContentType"] = ctype

    return s3.generate_presigned_url(
        ClientMethod="get_object",
        Params=params,
        ExpiresIn=expires_seconds
    )