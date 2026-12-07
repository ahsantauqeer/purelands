---
title: PureLands Chat
emoji: ⛰️
colorFrom: green
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
license: apache-2.0
short_description: Chat with a 200M model trained from scratch
models:
- ahsan1339/PureLands-200M-Chat
---

# PureLands Chat

This Space is a chat interface for [PureLands-200M-Chat](https://huggingface.co/ahsan1339/PureLands-200M-Chat), a 201M-parameter model trained from scratch. Replies stream from a small FastAPI server running on CPU.

API: `POST /api/chat` with this body:

```json
{"messages": [{"role": "user", "content": "Hi"}], "temperature": 0.7, "max_tokens": 300}
```

The response is server-sent events with `{"t": "<text piece>"}`, followed by `event: done`.
