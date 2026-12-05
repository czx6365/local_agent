"""启动：.venv/bin/python -m uvicorn api:app --app-dir rag --port 8000"""
from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI, HTTPException, Request, UploadFile, File, Depends
from knowledge_service import KnowledgeService, KnowledgeManager
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from main import create_agent


@asynccontextmanager
async def lifespan(app: FastAPI):
    # 启动时只初始化一次，复用现有命令行入口的构建逻辑。
    app.state.agent = await run_in_threadpool(create_agent)
    app.state.knowledge = KnowledgeService(app.state.agent)
    app.state.manager = KnowledgeManager(app.state.agent)
    yield


app = FastAPI(lifespan=lifespan)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=10000)


class ChatResponse(BaseModel):
    answer: str


def selected_knowledge(request: Request, kb: str = "default"):
    try:
        return request.app.state.manager.get(kb)
    except KeyError:
        raise HTTPException(404, "知识库不存在")


class CreateKnowledge(BaseModel):
    name: str = Field(min_length=1, max_length=60)


@app.get("/api/knowledge-bases")
def list_bases(request: Request):
    return request.app.state.manager.list()


@app.post("/api/knowledge-bases")
def create_base(payload: CreateKnowledge, request: Request):
    try:
        return request.app.state.manager.create(payload.name)
    except ValueError as exc:
        raise HTTPException(400, str(exc))


@app.post("/api/chat", response_model=ChatResponse)
def chat(payload: ChatRequest, service=Depends(selected_knowledge)):
    # 同步路由由 FastAPI 在线程池执行，不阻塞异步事件循环。
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="问题不能为空")
    if service.agent is None:
        raise HTTPException(409, "请先上传文件并重建该知识库的索引")
    try:
        with service.lock:
            answer = service.agent.run(question)
    except Exception:
        logging.exception("Agent 问答失败")
        raise HTTPException(status_code=502, detail="问答服务暂时不可用")
    return ChatResponse(answer=answer)


@app.get("/api/knowledge")
def knowledge(service=Depends(selected_knowledge)):
    with service.lock:
        return service.status()


@app.get("/api/files/content")
def preview(path: str, service=Depends(selected_knowledge)):
    try:
        with service.lock:
            return {"content": service.resolve(path).read_text(encoding="utf-8")}
    except (ValueError, OSError):
        raise HTTPException(404, "文件不存在或不可读取")


@app.post("/api/files")
def upload(file: UploadFile = File(...), service=Depends(selected_knowledge)):
    content = file.file.read(10 * 1024 * 1024 + 1)
    if len(content) > 10 * 1024 * 1024:
        raise HTTPException(413, "单文件不能超过 10 MB")
    try:
        with service.lock:
            service.upload(file.filename, content)
            return service.status()
    except (ValueError, UnicodeError) as exc:
        raise HTTPException(400, str(exc))


@app.delete("/api/files")
def delete(path: str, service=Depends(selected_knowledge)):
    try:
        with service.lock:
            service.delete(path)
            return service.status()
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(400, str(exc))


@app.post("/api/knowledge/rebuild")
def rebuild(service=Depends(selected_knowledge)):
    try:
        with service.lock:
            service.rebuild()
            return service.status()
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    except Exception:
        logging.exception("重建索引失败")
        raise HTTPException(500, "重建失败，当前会话继续使用原索引")
