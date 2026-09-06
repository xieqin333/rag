import json
import os
import re
import threading
import time
import uuid

from flask import (
    Flask,
    Response,
    jsonify,
    render_template,
    request,
    send_file,
    stream_with_context,
)

import knowledge.ollama as ollama_lib
import knowledge.vectorstore as store
from config import DB_PATH, DEFAULT_SETTINGS, OLLAMA_HOST, UPLOAD_DIR
from knowledge.chunker import split_into_chunks
from knowledge.embedder import embed_batch, make_embedder
from knowledge.parser import ImageOnly, ParseError, extract_file

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 800 * 1024 * 1024
app.config["JSON_AS_ASCII"] = False
app.config["TEMPLATES_AUTO_RELOAD"] = True

JOBS: dict = {}
JOBS_LOCK = threading.Lock()

_ILLEGAL_CHARS = re.compile(r"[\\/:*?\"<>|\x00-\x1f]")


def safe_filename(name: str) -> str:
    base = os.path.basename(name or "file").strip()
    base = base.replace(" ", "_")
    base = _ILLEGAL_CHARS.sub("_", base)
    base = base[:120]
    return base or "file"


# ---------------------------------------------------------------- pages
@app.route("/")
def page_index():
    return render_template("index.html")


@app.route("/knowledge")
def page_kb():
    return render_template("kb.html")


@app.route("/knowledge/<kb_id>")
def page_kb_detail(kb_id):
    if not store.get_kb(kb_id):
        return render_template("kb.html")
    return render_template("kb_detail.html", kb_id=kb_id)


@app.route("/chat")
def page_chat():
    return render_template("chat.html")


# ---------------------------------------------------------------- system api
@app.get("/api/health")
def api_health():
    try:
        models = ollama_lib.list_models()
        ollama_ok = True
    except Exception:
        models = []
        ollama_ok = False
    return jsonify({"ok": True, "ollama": ollama_ok, "models": models})


@app.get("/api/stats")
def api_stats():
    return jsonify(store.dashboard_stats())


@app.get("/api/settings")
def api_get_settings():
    return jsonify(store.get_settings())


@app.post("/api/settings")
def api_save_settings():
    patch = request.get_json(silent=True) or {}
    store.save_settings(patch)
    return jsonify({"ok": True, "settings": store.get_settings()})


@app.get("/api/models")
def api_models():
    try:
        models = ollama_lib.list_models()
        online = True
    except Exception:
        models = []
        online = False
    chat = [m for m in models if m["kind"] == "chat"]
    embed = [m for m in models if m["kind"] == "embed"]
    other = [m for m in models if m["kind"] not in ("chat", "embed")]
    return jsonify({
        "all": models,
        "chat": chat,
        "embed": embed,
        "other": other,
        "online": online,
        "host": OLLAMA_HOST,
    })


# ---------------------------------------------------------------- knowledge base api
@app.get("/api/kb")
def api_list_kb():
    return jsonify(store.list_kbs())


@app.post("/api/kb")
def api_create_kb():
    data = request.get_json(silent=True) or {}
    name = (data.get("name") or "").strip()
    if not name:
        return jsonify({"ok": False, "error": "知识库名称不能为空"}), 400
    kb_id = store.create_kb(
        name=name,
        description=data.get("description", ""),
        embed_model=data.get("embed_model", ""),
        chat_model=data.get("chat_model", ""),
        chunk_size=int(data.get("chunk_size") or DEFAULT_SETTINGS["chunk_size"]),
        overlap=int(data.get("overlap") or DEFAULT_SETTINGS["overlap"]),
        top_k=int(data.get("top_k") or DEFAULT_SETTINGS["top_k"]),
    )
    return jsonify({"ok": True, "kb": store.get_kb(kb_id)})


@app.get("/api/kb/<kb_id>")
def api_get_kb(kb_id):
    kb = store.get_kb(kb_id)
    if not kb:
        return jsonify({"ok": False, "error": "知识库不存在"}), 404
    return jsonify(kb)


@app.patch("/api/kb/<kb_id>")
def api_update_kb(kb_id):
    data = request.get_json(silent=True) or {}
    store.update_kb(kb_id, **data)
    return jsonify({"ok": True, "kb": store.get_kb(kb_id)})


@app.delete("/api/kb/<kb_id>")
def api_delete_kb(kb_id):
    store.delete_kb(kb_id)
    return jsonify({"ok": True})


@app.get("/api/kb/<kb_id>/documents")
def api_list_documents(kb_id):
    if not store.get_kb(kb_id):
        return jsonify({"ok": False, "error": "知识库不存在"}), 404
    return jsonify(store.list_documents(kb_id))


@app.get("/api/kb/<kb_id>/chunks")
def api_list_chunks(kb_id):
    doc_id = request.args.get("doc_id")
    limit = min(int(request.args.get("limit") or 200), 2000)
    return jsonify(store.list_chunks(kb_id, doc_id=doc_id, limit=limit))


@app.delete("/api/kb/<kb_id>/documents/<doc_id>")
def api_delete_document(kb_id, doc_id):
    store.delete_document(doc_id)
    path = _original_path(kb_id, doc_id)
    if path and os.path.exists(path):
        try:
            os.remove(path)
        except OSError:
            pass
    return jsonify({"ok": True})


@app.delete("/api/kb/<kb_id>/documents")
def api_clear_documents(kb_id):
    store.clear_documents(kb_id)
    folder = os.path.join(UPLOAD_DIR, kb_id)
    if os.path.isdir(folder):
        for f in os.listdir(folder):
            try:
                os.remove(os.path.join(folder, f))
            except OSError:
                pass
    return jsonify({"ok": True})


@app.get("/api/kb/<kb_id>/documents/<doc_id>/raw")
def api_download_original(kb_id, doc_id):
    path = _original_path(kb_id, doc_id)
    if not path or not os.path.exists(path):
        return jsonify({"ok": False, "error": "原始文件不存在"}), 404
    doc = store.get_document(doc_id)
    name = (doc["filename"] if doc else "download") or "download"
    return send_file(path, as_attachment=True, download_name=name)


def _original_path(kb_id, doc_id):
    folder = os.path.join(UPLOAD_DIR, kb_id)
    if not os.path.isdir(folder):
        return None
    for f in os.listdir(folder):
        if f.startswith(doc_id):
            return os.path.join(folder, f)
    return None


# ---------------------------------------------------------------- upload / jobs
@app.post("/api/kb/<kb_id>/upload")
def api_upload(kb_id):
    kb = store.get_kb(kb_id)
    if not kb:
        return jsonify({"ok": False, "error": "知识库不存在"}), 404
    files = request.files.getlist("files")
    if not files:
        return jsonify({"ok": False, "error": "未选择任何文件"}), 400

    payloads = []
    for f in files:
        name = safe_filename(f.filename)
        try:
            data = f.read()
        except Exception as e:
            return jsonify({"ok": False, "error": f"读取文件 {name} 失败: {e}"}), 400
        payloads.append((name, data))

    try:
        chunk_size = int(request.form.get("chunk_size", kb.get("chunk_size") or DEFAULT_SETTINGS["chunk_size"]))
        overlap = int(request.form.get("overlap", kb.get("overlap") or DEFAULT_SETTINGS["overlap"]))
        embed_model = (request.form.get("embed_model") or kb.get("embed_model") or "").strip()
    except (TypeError, ValueError):
        chunk_size, overlap = DEFAULT_SETTINGS["chunk_size"], DEFAULT_SETTINGS["overlap"]
    if not embed_model:
        settings = store.get_settings()
        embed_model = settings.get("embed_model") or "nomic-embed-text"

    job_id = uuid.uuid4().hex[:12]
    with JOBS_LOCK:
        JOBS[job_id] = {
            "id": job_id,
            "status": "running",
            "total": len(payloads),
            "done": 0,
            "current": "",
            "message": "准备中...",
            "embed_model": embed_model,
            "chunk_size": chunk_size,
            "overlap": overlap,
            "results": [],
        }

    thread = threading.Thread(
        target=_process_upload,
        args=(job_id, kb_id, payloads, embed_model, chunk_size, overlap),
        daemon=True,
    )
    thread.start()
    return jsonify({"ok": True, "job_id": job_id})


def _process_upload(job_id, kb_id, payloads, embed_model, chunk_size, overlap):
    folder = os.path.join(UPLOAD_DIR, kb_id)
    os.makedirs(folder, exist_ok=True)
    embedder = make_embedder(embed_model, OLLAMA_HOST)
    embedder_backend = getattr(embedder, "bearer", None) or "fallback"

    def _set(patch):
        with JOBS_LOCK:
            JOBS[job_id].update(patch)

    total = len(payloads)
    for i, (filename, raw) in enumerate(payloads, 1):
        doc_id = None
        try:
            _set({"current": filename, "message": f"处理中 {i}/{total}"})
            if not raw:
                raise ParseError("文件为空")
            ext = os.path.splitext(filename)[1]
            kind_pre = ext.lstrip(".").upper() or "未知"
            doc_id = store.add_document(kb_id, filename, kind_pre, len(raw))
            store_path = os.path.join(folder, f"{doc_id}{ext}")
            with open(store_path, "wb") as fh:
                fh.write(raw)

            parsed = extract_file(filename, raw)
            text = parsed["text"]
            chunks = split_into_chunks(text, chunk_size, overlap)
            if not chunks:
                raise ParseError("解析成功但未产生有效文本块")

            vectors = embed_batch(embedder, chunks)
            store.add_chunks(kb_id, doc_id, chunks, vectors)
            store.update_document(
                doc_id,
                status="indexed",
                kind=parsed["kind"],
                chars=parsed["chars"],
                chunk_count=len(chunks),
                note=parsed.get("note", ""),
            )
            result = {
                "filename": filename,
                "status": "indexed",
                "message": f"已解析,生成 {len(chunks)} 个分块 / {parsed['chars']} 字符",
                "chunks": len(chunks),
            }
        except ImageOnly as e:
            result = {"filename": filename, "status": "skipped", "message": str(e), "chunks": 0}
            if doc_id:
                store.update_document(doc_id, status="skipped", error=str(e))
        except ParseError as e:
            result = {"filename": filename, "status": "failed", "message": str(e), "chunks": 0}
            if doc_id:
                store.update_document(doc_id, status="failed", error=str(e))
        except Exception as e:
            result = {"filename": filename, "status": "failed", "message": f"处理异常: {e}", "chunks": 0}
            if doc_id:
                store.update_document(doc_id, status="failed", error=str(e))
        with JOBS_LOCK:
            JOBS[job_id]["results"].append(result)
            JOBS[job_id]["done"] = i
            JOBS[job_id]["message"] = f"已完成 {i}/{total}"

    with JOBS_LOCK:
        JOBS[job_id].update({"status": "done", "message": "处理完成", "current": "", "backend": embedder_backend})
    time.sleep(30)


@app.get("/api/jobs/<job_id>")
def api_job(job_id):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if not job:
        return jsonify({"ok": False, "error": "任务不存在"}), 404
    return jsonify(job)


# ---------------------------------------------------------------- search
@app.post("/api/search")
def api_search():
    data = request.get_json(silent=True) or {}
    kb_id = data.get("kb_id")
    query = (data.get("query") or "").strip()
    if not kb_id or not query:
        return jsonify({"ok": False, "error": "缺少参数"}), 400
    kb = store.get_kb(kb_id)
    if not kb:
        return jsonify({"ok": False, "error": "知识库不存在"}), 404
    settings = store.get_settings()
    embed_model = kb.get("embed_model") or settings.get("embed_model") or "nomic-embed-text"
    top_k = int(data.get("top_k") or settings.get("top_k") or 5)
    embedder = make_embedder(embed_model, OLLAMA_HOST)
    hits = store.search_chunks(embedder, kb_id, query, top_k)
    docs = {d["id"]: d for d in store.list_documents(kb_id)}
    for h in hits:
        doc = docs.get(h["doc_id"]) or {}
        h["filename"] = doc.get("filename", "")
        h["status"] = doc.get("status", "")
    return jsonify({"ok": True, "query": query, "results": hits, "embed_model": embed_model,
                    "backend": getattr(embedder, "bearer", None) or "fallback"})


# ---------------------------------------------------------------- chat (SSE)
@app.post("/api/chat")
def api_chat():
    data = request.get_json(silent=True) or {}
    message = (data.get("message") or "").strip()
    if not message:
        return jsonify({"ok": False, "error": "消息不能为空"}), 400

    kb_id = data.get("kb_id")
    use_rag = bool(data.get("use_rag", False))
    model = data.get("model") or ""
    temperature = float(data.get("temperature", DEFAULT_SETTINGS["temperature"]))
    top_k = int(data.get("top_k") or DEFAULT_SETTINGS["top_k"])
    history = data.get("history") or []

    settings = store.get_settings()
    if not model:
        model = settings.get("chat_model") or ""
    system_prompt = data.get("system_prompt") or settings.get("system_prompt") or ""

    messages = []
    sources = []
    embed_model = settings.get("embed_model") or "nomic-embed-text"
    kb = store.get_kb(kb_id) if kb_id else None
    doc_names = {}

    def gen():
        if not model:
            yield _sse({"type": "error", "message": "请先在设置中选择对话模型"})
            return

        if use_rag and kb:
            yield _sse({"type": "status", "message": "正在检索知识库..."})
            embed_model_use = kb.get("embed_model") or embed_model
            try:
                embedder = make_embedder(embed_model_use, OLLAMA_HOST)
                hits = store.search_chunks(embedder, kb_id, message, top_k)
            except Exception as e:
                hits = []
                yield _sse({"type": "status", "message": f"知识库检索失败,将不带资料回答: {e}"})
            docs = {d["id"]: d for d in store.list_documents(kb_id)}
            context_parts = []
            for i, h in enumerate(hits, 1):
                doc = docs.get(h["doc_id"]) or {}
                doc_names[h["doc_id"]] = doc.get("filename", "")
                header = f"[{i}] 来源: {doc.get('filename', '未知文档')} (相似度 {h['score']:.3f})"
                context_parts.append(f"{header}\n{h['text']}")
                sources.append({
                    "id": h["id"],
                    "doc_id": h["doc_id"],
                    "filename": doc.get("filename", ""),
                    "score": round(h["score"], 4),
                    "snippet": h["text"][:600],
                    "full": h["text"],
                })
            if context_parts:
                context = ("\n\n以下是知识库中与该问题相关的资料片段:\n\n"
                           + "\n\n".join(context_parts)
                           + "\n\n请结合上述资料回答,如需引用可在回答中用 [1][2] 标注来源。")
                sys_text = system_prompt + "\n\n" + context
            else:
                sys_text = system_prompt + "\n(检索知识库后未找到相关资料,请告知用户并在知识库外进行合理回答。)"
            messages.append({"role": "system", "content": sys_text})
            yield _sse({"type": "sources_ready", "count": len(sources)})
        else:
            messages.append({"role": "system", "content": system_prompt or "你是一个乐于助人的助手。"})

        for h in history[-12:]:
            role = h.get("role")
            content = h.get("content")
            if role in {"user", "assistant"} and content:
                messages.append({"role": role, "content": content})
        messages.append({"role": "user", "content": message})

        yield _sse({"type": "status", "message": "正在生成回答..."})
        try:
            for event in ollama_lib.stream_chat(model, messages, temperature):
                if event.get("finish"):
                    if event.get("error"):
                        yield _sse({"type": "error", "message": event["error"]})
                    else:
                        yield _sse({"type": "done", "message_id": uuid.uuid4().hex[:12],
                                    "stats": event.get("stats", {})})
                    yield _sse({
                        "type": "end",
                        "sources": sources,
                        "doc_names": doc_names,
                        "model": model,
                        "use_rag": use_rag,
                    })
                    return
                yield _sse({"type": "delta", "text": event.get("delta", "")})
        except Exception as e:
            yield _sse({"type": "error", "message": f"生成失败: {e}"})
            yield _sse({"type": "end", "sources": [], "doc_names": {}, "model": model, "use_rag": use_rag})

    headers = {
        "Cache-Control": "no-cache",
        "X-Accel-Buffering": "no",
        "Connection": "keep-alive",
    }
    return Response(stream_with_context(gen()), mimetype="text/event-stream", headers=headers)


def _sse(obj: dict):
    try:
        return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"
    except (TypeError, ValueError):
        return f"data: {json.dumps({'type': 'error', 'message': '序列化失败'}, ensure_ascii=False)}\n\n"


# ---------------------------------------------------------------- bootstrap
def main():
    store.init_db()
    print("=" * 60)
    print("  本地知识库 RAG 平台 (Flask + Ollama)")
    print(f"  Ollama: {OLLAMA_HOST}")
    print(f"  数据目录: {os.path.abspath(DATA_DIR)}")
    print("=" * 60)
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)


DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

if __name__ == "__main__":
    main()