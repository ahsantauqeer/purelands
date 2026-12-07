---
title: PureLands Chat
emoji: ⛰️
colorFrom: green
colorTo: yellow
sdk: static
app_file: index.html
pinned: false
license: apache-2.0
short_description: A 200M model trained from scratch, running in your browser
models:
- ahsan1339/PureLands-200M-Chat
---

# PureLands Chat

You can chat with [PureLands-200M-Chat](https://huggingface.co/ahsan1339/PureLands-200M-Chat), a 201M-parameter model trained from scratch. The model runs **entirely in your browser** using onnxruntime-web, so your messages never leave your device.

- **With WebGPU:** an fp16 model (403 MB) runs on your GPU.
- **Without WebGPU:** an int8 model (383 MB) runs on your CPU.
- **Download:** the model downloads once and stays cached in your browser.
- **Faster CPU mode:** open the Space directly at its own URL, not inside the Hugging Face page. That enables multi-threading.
- **Force CPU mode:** add `?cpu` to the URL.
