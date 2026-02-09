import os
import secrets
from typing import Dict, Any
import tempfile
from werkzeug.utils import secure_filename
from s3_utils import s3_presign_get
from processing import process_rppg_video
from s3_utils import s3_put_file, s3_put_json, build_session_prefix, now_utc_iso

from flask import Flask, redirect, url_for, session, request, jsonify, render_template
from dotenv import load_dotenv
from authlib.integrations.flask_client import OAuth

from s3_utils import (
    build_session_prefix,
    now_utc_iso,
    s3_put_json,
    list_user_sessions,
)

load_dotenv()

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "dev-secret-change-me")

# --- Google OAuth setup ---
oauth = OAuth(app)

GOOGLE_CLIENT_ID = os.getenv("GOOGLE_CLIENT_ID", "")
GOOGLE_CLIENT_SECRET = os.getenv("GOOGLE_CLIENT_SECRET", "")
GOOGLE_REDIRECT_URI = os.getenv("GOOGLE_REDIRECT_URI", "http://127.0.0.1:5000/auth/callback")

if not GOOGLE_CLIENT_ID or not GOOGLE_CLIENT_SECRET:
    print("WARNING: GOOGLE_CLIENT_ID / GOOGLE_CLIENT_SECRET missing. Google login won't work yet.")

oauth.register(
    name="google",
    client_id=GOOGLE_CLIENT_ID,
    client_secret=GOOGLE_CLIENT_SECRET,
    server_metadata_url="https://accounts.google.com/.well-known/openid-configuration",
    client_kwargs={"scope": "openid email profile"},
)


def login_required(fn):
    from functools import wraps

    @wraps(fn)
    def wrapper(*args, **kwargs):
        if "user" not in session:
            return redirect(url_for("login"))
        return fn(*args, **kwargs)

    return wrapper


@app.get("/")
@login_required
def home():
    user = session["user"]
    return render_template("dashboard.html", user=user)


@app.get("/login")
def login():
    return render_template("login.html")


@app.get("/auth/google")
def auth_google():
    # CSRF protection via nonce/state
    nonce = secrets.token_urlsafe(16)
    session["nonce"] = nonce
    return oauth.google.authorize_redirect(GOOGLE_REDIRECT_URI, nonce=nonce)


@app.get("/auth/callback")
def auth_callback():
    token = oauth.google.authorize_access_token()
    nonce = session.pop("nonce", None)

    userinfo = oauth.google.parse_id_token(token, nonce=nonce)
    # userinfo contains email, name, picture, sub, etc.

    session["user"] = {
        "email": userinfo.get("email"),
        "name": userinfo.get("name") or userinfo.get("email"),
        "picture": userinfo.get("picture"),
        "user_id": userinfo.get("sub"),  # stable unique id from Google
    }
    return redirect(url_for("home"))


@app.get("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


# ---------- API: sessions (S3-backed) ----------

@app.post("/api/start-session")
@login_required
def start_session():
    """
    Creates a session folder in S3 and stores session_meta.json.
    Frontend will then record video for ~90s and send finish request later.
    """
    user = session["user"]
    user_id = user["user_id"]

    session_id = secrets.token_hex(8)
    prefix = build_session_prefix(user_id, session_id)

    meta: Dict[str, Any] = {
        "session_id": session_id,
        "user_id": user_id,
        "email": user["email"],
        "timestamp_utc": now_utc_iso(),
        "duration_seconds": 90,
        "note": "Created session; processing will run on finish.",
    }

    s3_put_json(prefix + "session_meta.json", meta)
    return jsonify({"ok": True, "session_id": session_id})


@app.get("/api/history")
@login_required
def history():
    user = session["user"]
    user_id = user["user_id"]

    sessions = list_user_sessions(user_id, limit=10)
    return jsonify({"ok": True, "sessions": sessions})
@app.get("/api/report-links")
@login_required
def report_links():
    """
    Returns two presigned URLs for the latest report of a given session:
      - view_url (inline)
      - download_url (attachment)
    """
    user = session["user"]
    user_id = user["user_id"]

    session_id = request.args.get("session_id")
    if not session_id:
        return jsonify({"ok": False, "error": "session_id is required"}), 400

    prefix = build_session_prefix(user_id, session_id)
    report_key = prefix + "report.html"

    view_url = s3_presign_get(
        report_key,
        expires_seconds=300,
        response_content_disposition='inline; filename="Wellio_Report.html"'
    )

    download_url = s3_presign_get(
        report_key,
        expires_seconds=300,
        response_content_disposition='attachment; filename="Wellio_Report.html"'
    )

    return jsonify({
        "ok": True,
        "session_id": session_id,
        "view_url": view_url,
        "download_url": download_url
    })


@app.get("/api/report-links-latest")
@login_required
def report_links_latest():
    """
    Finds the latest session from S3 summaries and returns presigned report links.
    """
    user = session["user"]
    user_id = user["user_id"]

    sessions = list_user_sessions(user_id, limit=1)
    if not sessions:
        return jsonify({"ok": False, "error": "No sessions found"}), 404

    latest = sessions[0]
    session_id = latest.get("session_id")
    if not session_id:
        return jsonify({"ok": False, "error": "Latest session has no session_id"}), 500

    prefix = build_session_prefix(user_id, session_id)
    report_key = prefix + "report.html"

    view_url = s3_presign_get(
        report_key,
        expires_seconds=300,
        response_content_disposition='inline; filename="Wellio_Report.html"'
    )
    download_url = s3_presign_get(
        report_key,
        expires_seconds=300,
        response_content_disposition='attachment; filename="Wellio_Report.html"'
    )

    return jsonify({
        "ok": True,
        "session_id": session_id,
        "view_url": view_url,
        "download_url": download_url
    })

# Placeholder: You will connect your existing rPPG pipeline here later
@app.post("/api/finish-session")
@login_required
def finish_session():
    """
    Receives a recorded video file (webm) + session_id,
    processes it, uploads summary + plots + report to S3.
    """
    user = session["user"]
    user_id = user["user_id"]

    session_id = request.form.get("session_id")
    if not session_id:
        return jsonify({"ok": False, "error": "session_id is required"}), 400

    if "video" not in request.files:
        return jsonify({"ok": False, "error": "video file is required"}), 400

    video_file = request.files["video"]
    filename = secure_filename(video_file.filename or "session.webm")

    prefix = build_session_prefix(user_id, session_id)

    # Save uploaded video temporarily (we do NOT upload raw video to S3 by default)
    with tempfile.TemporaryDirectory() as tmpdir:
        video_path = os.path.join(tmpdir, filename)
        video_file.save(video_path)

        out_dir = os.path.join(tmpdir, "out")
        artifacts = process_rppg_video(video_path, out_dir)

        # Add session metadata to summary
        summary = {
            "session_id": session_id,
            "user_id": user_id,
            "email": user["email"],
            "timestamp_utc": now_utc_iso(),
            **artifacts.summary,
        }

        # Upload summary.json
        s3_put_json(prefix + "summary.json", summary)

        # Upload plots
        for p in artifacts.plot_paths:
            key = prefix + os.path.basename(p)
            s3_put_file(key, p, content_type="image/png")

        # Upload report.html
        report_key = prefix + "report.html"
        s3_put_file(report_key, artifacts.report_html_path, content_type="text/html")

    return jsonify({
        "ok": True,
        "session_id": session_id,
        "uploaded": {
            "summary": prefix + "summary.json",
            "report": prefix + "report.html",
            "plots": [prefix + "waveform.png", prefix + "psd.png", prefix + "rr_intervals.png"],
        }
    })
if __name__ == "__main__":
    app.run(debug=True)