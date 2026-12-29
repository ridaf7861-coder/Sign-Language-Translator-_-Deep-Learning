"""
app.py – Gradio web app for the final model (Phase 8).

Record one ASL sign with the webcam (or upload a short video). The app finds the hands and body with
MediaPipe, runs the 1D-CNN (no face points) and shows the top-5 words, or "Unknown sign" when the
energy score is below the threshold chosen on validation data in Phase 6. The result is read aloud with the
offline espeak-ng voice.

Runs on Hugging Face Spaces (CPU) or locally:  pip install -r requirements.txt && python app.py
"""
import os
import shutil
import subprocess
import tempfile

import gradio as gr

try:                                         # Hugging Face ZeroGPU (free tier) refuses to start without one
    import spaces                            # @spaces.GPU function. The app runs on CPU and never calls it,
                                             # so it uses no GPU quota.
    @spaces.GPU(duration=10)
    def _zerogpu_placeholder():
        return None
except ImportError:                          # local runs / other hardware
    pass

from inference import SignRecognizer

HERE = os.path.dirname(os.path.abspath(__file__))
REC = SignRecognizer(HERE, mediapipe_dir=os.path.join(HERE, "mediapipe_models"))
CFG = REC.config
RES = CFG.get("results", {})


ESPEAK = shutil.which("espeak-ng") or shutil.which("espeak")      # installed through packages.txt


def speech_file(text):
    """Text -> WAV file with the offline espeak-ng voice (None if speech is off or espeak is missing)."""
    if not text or not ESPEAK:
        return None
    path = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
    try:
        subprocess.run([ESPEAK, "-v", "en-us", "-s", "140", "-w", path, text], check=True, timeout=20)
        return path
    except Exception:
        return None


def recognise(video, mirror, trim, speak):
    if not video:
        return "### Record or upload a video first", {}, "", None
    try:
        r = REC.predict(video, mirror=mirror, trim=trim)
    except Exception as e:                                   # unreadable file, no frames, ...
        return f"### Could not read the video\n{e}", {}, "", None
    if r["no_hands"]:
        headline = "### No hands found\nMake sure both hands and your upper body are in the picture, in good light."
    elif r["known"]:
        headline = f"## {r['top'][0][0].upper()}"
    else:
        headline = (f"## Unknown sign\nThis does not look like one of the {len(REC.glosses)} words the model knows "
                    f"(closest guess: *{r['top'][0][0]}*).")
    details = (f"| | |\n|---|---|\n"
               f"| Energy score / threshold τ | {r['energy']:.2f} / {r['tau']:.2f} → "
               f"{'known' if r['known'] else 'unknown'} |\n"
               f"| Frames used / read | {r['frames_used']} / {r['frames_read']} |\n"
               f"| Hand seen in frames (left / right) | {r['left_hand_seen']:.0%} / {r['right_hand_seen']:.0%} |\n"
               f"| Shoulders found | {'yes' if r['shoulders_found'] else 'no (fallback scaling)'} |\n"
               f"| Time: landmarks / model | {r['landmark_seconds']} s / {r['model_ms']} ms |")
    if r["no_hands"]:
        to_say = ""
    else:
        to_say = r["top"][0][0] if r["known"] else "Unknown sign"
    return headline, {w: p for w, p in r["top"]}, details, (speech_file(to_say) if speak else None)


about = f"""
**Model:** 1D-CNN without face points ({CFG.get('params', 0):,} parameters), trained on the 100 most common
words of **WLASL** (WLASL100) from MediaPipe hand and body landmarks.

**Test results on signers never seen in training** (138 videos): top-1 {RES.get('si_test_top1', float('nan')):.1%},
top-5 {RES.get('si_test_top5', float('nan')):.1%}, macro-F1 {RES.get('si_test_macro_f1', float('nan')):.1%}.
Unknown-sign detection is still weak (about {RES.get('unknown_rejected_all', float('nan')):.0%} of unknown signs
rejected), so the app will often guess a known word for a sign it never learned.

**Tips:** one sign per video · start recording, sign, then stop · upper body and both hands visible · plain
background and good light. Webcam videos in some browsers are mirrored – if your right hand shows as "left",
tick *Flip left-right*.

*Student project – NIIT Lahore, Deep Learning Lab (AI335L). Not a replacement for an interpreter.*
"""

with gr.Blocks(title="ASL Sign Recognition (WLASL100)") as demo:
    gr.Markdown("# Real-Time ASL Sign Recognition\nRecord **one** American Sign Language word, then press **Recognise**.")
    with gr.Row():
        with gr.Column():
            video = gr.Video(sources=["webcam", "upload"], label="Your sign (2–4 seconds)", format="mp4")
            with gr.Row():
                mirror = gr.Checkbox(False, label="Flip left-right")
                trim = gr.Checkbox(True, label="Cut still frames at start / end")
                speak = gr.Checkbox(True, label="🔊 Speak the result")
            btn = gr.Button("Recognise", variant="primary")
        with gr.Column():
            headline = gr.Markdown()
            top5 = gr.Label(num_top_classes=5, label="Top-5 words")
            details = gr.Markdown()
            voice = gr.Audio(label="🔊 Voice (press ▶ to play again)", type="filepath", autoplay=True,
                             interactive=False)
    with gr.Accordion("Words the model knows", open=False):
        gr.Markdown(", ".join(sorted(REC.glosses)))
    with gr.Accordion("About this model", open=False):
        gr.Markdown(about)
    btn.click(recognise, [video, mirror, trim, speak], [headline, top5, details, voice])

if __name__ == "__main__":
    demo.launch()
