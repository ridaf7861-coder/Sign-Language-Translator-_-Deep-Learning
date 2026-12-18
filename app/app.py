"""
app.py – real-time webcam web app (Gradio), built in Phase 8 (Week 4).

Pipeline: webcam -> MediaPipe -> 64-frame buffer -> motion gate ->
model every 8 frames -> smoothing -> threshold -> word or "Unknown Sign".
"""
