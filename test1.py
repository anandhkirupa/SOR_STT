from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
import torch
import torchaudio

# Load model and processor
model_name = "vitouphy/wav2vec2-xls-r-300m-timit-phoneme"
processor = Wav2Vec2Processor.from_pretrained(model_name)
model = Wav2Vec2ForCTC.from_pretrained(model_name)

# Load audio file (should be 16 kHz, mono)
speech_array, sampling_rate = torchaudio.load("D:/Kirupa/SOR/phone.wav")
if sampling_rate != 16000:
    resampler = torchaudio.transforms.Resample(orig_freq=sampling_rate, new_freq=16000)
    speech_array = resampler(speech_array)

# Model expects shape (batch, samples)
input_values = processor(speech_array.squeeze(), return_tensors="pt", sampling_rate=16000).input_values

# Get logits and decode
with torch.no_grad():
    logits = model(input_values).logits
    predicted_ids = torch.argmax(logits, dim=-1)
    # decode to phoneme sequence
    transcription = processor.batch_decode(predicted_ids)[0]

print("Phoneme sequence:")
print(transcription)
