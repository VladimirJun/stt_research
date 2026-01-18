import torch
import librosa
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC

MODEL_NAME = "jonatasgrosman/wav2vec2-large-xlsr-53-russian"
AUDIO_PATH = "test_audio.wav"

# загрузка аудио
waveform, sr = librosa.load(AUDIO_PATH, sr=16000)

processor = Wav2Vec2Processor.from_pretrained(MODEL_NAME)
model = Wav2Vec2ForCTC.from_pretrained(MODEL_NAME)

model.eval()

inputs = processor(
    waveform,
    sampling_rate=16000,
    return_tensors="pt",
    padding=True
)

with torch.no_grad():
    logits = model(**inputs).logits

predicted_ids = torch.argmax(logits, dim=-1)
text = processor.decode(predicted_ids[0])

print(text.lower())
