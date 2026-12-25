---
title: MedscanAI chest X-ray demo
emoji: 🩻
colorFrom: indigo
colorTo: blue
sdk: gradio
sdk_version: 6.34.0
app_file: app.py
pinned: false
---

# MedscanAI web demo (server side)

Research prototype, not a medical device.

The model runs on the server and is never sent to the visitor. The page asks for a user name and password. Uploaded images are read once in memory and are not saved by the app.

## Running it on a Hugging Face Space (free CPU)

1. Create a new Space, SDK "Gradio", hardware "CPU basic". The Space can be public: the page is behind the password and the model is not in the Space.
2. Add the three files of this folder to the Space: `app.py`, `requirements.txt`, `README.md`.
3. In the Space's Settings, under "Variables and secrets", add these as **secrets**:
   - `DEMO_PASSWORD`: the password visitors must enter (user name is `medscan` unless `DEMO_USER` is set)
   - `GH_TOKEN`: a GitHub fine-grained token with read-only "Contents" access to `MedscanAI-org/medscanai-chest-xray` only
4. The Space builds and starts. On first start it fetches the model from the private GitHub repository (356 MB), checks its checksum and loads it.

One reading takes a few seconds on the free CPU.

## Local test

`MEDSCAN_CKPT=/path/to/exp015_teacher_raddino_728_best.pt DEMO_PASSWORD=... python app.py`, then open http://localhost:7860.
