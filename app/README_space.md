---
title: ASL Sign Recognition (WLASL100)
emoji: 🤟
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12"
app_file: app.py
pinned: false
short_description: Recognise one ASL word from a webcam clip (WLASL100)
---

# Real-Time ASL Sign Recognition

Record one American Sign Language word with your webcam (or upload a short clip). The app finds the hands and
upper body with MediaPipe, runs a small 1D-CNN trained on the 100 most common words of the WLASL dataset, and
shows the top-5 words – or **Unknown sign** when the model is not confident it is one of its 100 words.

Student project – NASTP Institute of Information Technology (NIIT), Lahore, Deep Learning Lab (AI335L).
Team: Eman Muzammil, Rida Fatima, Hamna Aftab, Fatima Khan. Instructor: M. Haseeb.

Code and full results: https://github.com/ridaf7861-coder/Sign-Language-Translator-_-Deep-Learning

**Limits:** trained on about 7 videos per word, so accuracy on new people is about 30% (top-1) and 63% (top-5);
unknown-sign detection is weak. Not a replacement for a human interpreter.
