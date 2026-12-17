
"""Flask web application for the AI Research & Content Creation Crew."""

import logging
import os
from pathlib import Path

# Vercel serverless filesystem fix
if os.getenv("VERCEL"):
    os.environ["HOME"] = "/tmp"
    os.environ["CREWAI_STORAGE_DIR"] = "/tmp/crewai"
    os.environ["XDG_DATA_HOME"] = "/tmp/.local/share"
    os.environ["XDG_CONFIG_HOME"] = "/tmp/.config"
    os.environ["XDG_CACHE_HOME"] = "/tmp/.cache"

    for directory in (
        "/tmp/crewai",
        "/tmp/.local/share",
        "/tmp/.config",
        "/tmp/.cache",
    ):
        Path(directory).mkdir(parents=True, exist_ok=True)

# Load environment variables
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from flask import Flask, jsonify, render_template, request
from crew_pipeline import MAX_TOPIC_LENGTH, has_api_key, run_pipeline

app = Flask(__name__)
logging.basicConfig(level=logging.INFO)


@app.get("/")
def index():
    return render_template("index.html", live_mode=has_api_key())


@app.get("/health")
def health():
    return jsonify(
        status="ok",
        live_mode=has_api_key()
    )


@app.post("/api/generate")
def generate():
    data = request.get_json(silent=True) or {}
    topic = str(data.get("topic", "")).strip()

    if not topic:
        return jsonify(error="Please enter a topic."), 400

    if len(topic) > MAX_TOPIC_LENGTH:
        return jsonify(
            error=f"Topic must be {MAX_TOPIC_LENGTH} characters or fewer."
        ), 400

    try:
        result = run_pipeline(topic)

    except Exception as exc:
        app.logger.exception("Content pipeline failed")
        return jsonify(error=f"Generation failed: {exc}"), 500

    return jsonify(result)


@app.errorhandler(404)
def not_found(_):
    return jsonify(error="Not found"), 404


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=False)
