import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
UPLOAD_DIR = os.path.join(DATA_DIR, "uploads")
DB_PATH = os.path.join(DATA_DIR, "app.db")

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")

DEFAULT_EMBED_MODEL = "nomic-embed-text"

DEVICE = os.environ.get("RAG_DEVICE", "auto")

DEFAULT_SETTINGS = {
    "chat_model": "qwen3:1.7b",
    "embed_model": DEFAULT_EMBED_MODEL,
    "temperature": 0.7,
    "top_k": 5,
    "chunk_size": 500,
    "overlap": 50,
    "system_prompt": (
        "你是一名知识库智能助手。请优先依据下面提供的【知识库资料】回答用户问题。\n"
        "要求：\n"
        "1. 回答要准确、条理清晰，使用和用户相同的语言。\n"
        "2. 如果资料中没有相关信息，请明确说明“知识库中没有找到相关内容”，并给出合理的通用建议，不要编造。\n"
        "3. 引用资料时可以在末尾标注来源片段序号，例如 [1]、[2]。\n"
    ),
}

ALLOWED_LLM_MODELS_KIND = {"chat", "embed", "other"}