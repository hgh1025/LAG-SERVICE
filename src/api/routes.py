from fastapi import FastAPI
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import BaseModel

from src.pipeline import RAGPipeline


class Message(BaseModel):
    role: str  # "user" | "assistant"
    content: str


class ChatRequest(BaseModel):
    question: str
    chat_history: list[Message] = []


def _to_lc_messages(history):
    msgs = []
    for m in history:
        if m.role == "user":
            msgs.append(HumanMessage(content=m.content))
        elif m.role == "assistant":
            msgs.append(AIMessage(content=m.content))
    return msgs


def create_app(config_path):
    pipeline = RAGPipeline(config_path)
    app = FastAPI(title=pipeline.cfg["ui"]["title"])

    @app.get("/health")
    def health():
        return {"status": "ok", "service": pipeline.cfg["service"]["name"]}

    @app.post("/chat")
    def chat(req: ChatRequest):
        answer = pipeline.invoke(req.question, _to_lc_messages(req.chat_history))
        return {"answer": answer}

    return app
