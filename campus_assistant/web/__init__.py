"""Flask web app: chat assistant + structured announcement feed."""
from __future__ import annotations

from flask import Flask, jsonify, render_template, request

from ..service import AssistantService


def create_app(service: AssistantService | None = None) -> Flask:
    app = Flask(__name__, template_folder="templates", static_folder="static")
    app.config["JSON_AS_ASCII"] = False
    svc = service or AssistantService()
    app.config["SERVICE"] = svc

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/api/stats")
    def stats():
        return jsonify(svc.stats())

    @app.get("/api/announcements")
    def announcements():
        return jsonify(svc.list(category=request.args.get("category") or None, q=request.args.get("q") or None,
                                upcoming=request.args.get("upcoming") == "1",
                                limit=int(request.args.get("limit", 200)),
                                department=request.args.get("department") or None))

    @app.post("/api/ask")
    def ask():
        body = request.get_json(force=True, silent=True) or {}
        question = (body.get("question") or "").strip()
        if not question:
            return jsonify({"error": "question is required"}), 400
        return jsonify(svc.ask(question, mode=body.get("mode", "rules")))

    @app.post("/api/analyze")
    def analyze():
        body = request.get_json(force=True, silent=True) or {}
        if not (body.get("text") or "").strip():
            return jsonify({"error": "text is required"}), 400
        return jsonify(svc.analyze(body.get("title", ""), body["text"], body.get("published")))

    @app.post("/api/announcements")
    def add():
        body = request.get_json(force=True, silent=True) or {}
        if not (body.get("text") or "").strip():
            return jsonify({"error": "text is required"}), 400
        return jsonify(svc.add(body.get("title", ""), body["text"], body.get("source", "user"),
                               body.get("published"))), 201

    labeling = {}

    def lab():
        if "svc" not in labeling:  # built on first use (processes the Test C sample once)
            from ..service import LabelingService
            labeling["svc"] = LabelingService(svc.data_dir, svc.processor)
        return labeling["svc"]

    @app.get("/label")
    def label_page():
        return render_template("label.html")

    @app.get("/api/label/items")
    def label_items():
        return jsonify(lab().items_for(request.args.get("annotator", "")))

    @app.post("/api/label")
    def label_save():
        body = request.get_json(force=True, silent=True) or {}
        if not (body.get("annotator") or "").strip():
            return jsonify({"error": "annotator is required"}), 400
        try:
            return jsonify(lab().save(body["annotator"].strip(), body.get("id", ""), body.get("label", "")))
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

    return app
