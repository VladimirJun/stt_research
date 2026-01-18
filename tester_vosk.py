import wave
import json
from vosk import Model, KaldiRecognizer

MODEL_PATH = "models/vosk-model-ru-0.42"
AUDIO_PATH = "test_audio.wav"

wf = wave.open(AUDIO_PATH, "rb")

assert wf.getnchannels() == 1
assert wf.getsampwidth() == 2
assert wf.getframerate() == 16000

model = Model(MODEL_PATH)
rec = KaldiRecognizer(model, wf.getframerate())

rec.SetWords(True)  # ВАЖНО: таймкоды слов

results = []

while True:
    data = wf.readframes(4000)
    if len(data) == 0:
        break

    if rec.AcceptWaveform(data):
        results.append(json.loads(rec.Result()))

results.append(json.loads(rec.FinalResult()))

print(json.dumps(results, indent=2, ensure_ascii=False))
