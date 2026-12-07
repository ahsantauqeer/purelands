"""PureLands chat server: FastAPI + a streaming /api/chat endpoint + the web UI (static/index.html).

Run locally:  MODEL_DIR=<folder with model.safetensors + config.json> uvicorn app:app --port 7860
On the Space it downloads ahsan1339/PureLands-200M-Chat from the Hub.
"""
import json
import os
import threading
import time
from dataclasses import fields

import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
from safetensors.torch import load_file

from chat_format import fit_history, stream_text
from config import ModelConfig
from model import GPT

REPO = os.environ.get("MODEL_REPO", "ahsan1339/PureLands-200M-Chat")
HERE = os.path.dirname(os.path.abspath(__file__))
MAX_NEW = 512
MAX_CHARS = 4000

torch.set_num_threads(max(1, os.cpu_count() or 1))


def load():
    d = os.environ.get("MODEL_DIR")
    if not d:
        from huggingface_hub import snapshot_download
        d = snapshot_download(REPO, allow_patterns=["config.json", "model.safetensors"])
    cfg = json.load(open(os.path.join(d, "config.json")))
    known = {f.name for f in fields(ModelConfig)}
    m = GPT(ModelConfig(**{k: v for k, v in cfg.items() if k in known}))
    m.load_state_dict(load_file(os.path.join(d, "model.safetensors")))
    return m.eval()


model = load()
# One generation at a time (small CPU box); others wait their turn. A semaphore, not a Lock, because the
# streaming generator is advanced from different worker threads.
lock = threading.BoundedSemaphore(1)
busy = threading.Event()
app = FastAPI(title="PureLands chat")


class Msg(BaseModel):
    role: str
    content: str


class ChatReq(BaseModel):
    messages: list[Msg]
    temperature: float = Field(0.7, ge=0.0, le=1.5)
    top_p: float = Field(0.9, gt=0.0, le=1.0)
    max_tokens: int = Field(300, ge=16, le=MAX_NEW)


@app.get("/")
def index():
    return FileResponse(os.path.join(HERE, "static", "index.html"))


@app.get("/api/health")
def health():
    return {"ok": True, "model": REPO, "busy": busy.is_set()}


@app.post("/api/chat")
async def chat(req: ChatReq, request: Request):
    msgs = [m for m in req.messages if m.role in ("user", "assistant") and m.content.strip()]
    if not msgs or msgs[-1].role != "user":
        raise HTTPException(400, "the last message must be from the user")
    if any(len(m.content) > MAX_CHARS for m in msgs):
        raise HTTPException(400, f"messages are limited to {MAX_CHARS} characters")
    history = [{"role": m.role, "content": m.content} for m in msgs[:-1]]
    ids = fit_history(history, msgs[-1].content, req.max_tokens, model.cfg.block_size)

    stopped = threading.Event()

    def gen():
        waited = time.time()
        while not lock.acquire(timeout=0.5):
            if stopped.is_set():
                return
            yield ": waiting\n\n"                     # SSE comment: keeps the connection alive in the queue
        try:
            busy.set()
            yield f"event: start\ndata: {json.dumps({'queued_s': round(time.time() - waited, 1)})}\n\n"
            n, t0 = 0, time.time()
            for piece in stream_text(model, ids, max_new_tokens=req.max_tokens, temperature=req.temperature,
                                     top_p=req.top_p, should_stop=stopped.is_set):
                n += 1
                yield f"data: {json.dumps({'t': piece})}\n\n"
            dt = time.time() - t0
            yield f"event: done\ndata: {json.dumps({'pieces': n, 'seconds': round(dt, 1)})}\n\n"
        finally:
            busy.clear()
            lock.release()

    async def stream():
        it = gen()
        try:
            while True:
                if await request.is_disconnected():
                    stopped.set()
                    break
                try:
                    chunk = await run_next(it)
                except StopIteration:
                    break
                yield chunk
        finally:
            stopped.set()
            try:
                it.close()      # runs gen's finally: releases the lock even if the client left mid-reply
            except ValueError:  # still running in a worker thread: it sees `stopped` and exits on its own
                pass

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


async def run_next(it):
    import asyncio
    sentinel = object()
    v = await asyncio.to_thread(next, it, sentinel)
    if v is sentinel:
        raise StopIteration
    return v


@app.exception_handler(Exception)
async def errors(_, e):
    return JSONResponse({"error": str(e)}, status_code=500)
