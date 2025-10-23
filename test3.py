# from transformers import Wav2Vec2PhonemeForCTC, Wav2Vec2FeatureExtractor
# import torchaudio

# model = Wav2Vec2PhonemeForCTC.from_pretrained("facebook/wav2vec2-base-960h-phoneme")
# feat = Wav2Vec2FeatureExtractor.from_pretrained("facebook/wav2vec2-base-960h-phoneme")

# speech, sr = torchaudio.load("phone.wav")
# inputs = feat(speech.squeeze().numpy(), sampling_rate=sr, return_tensors="pt")
# logits = model(**inputs).logits
# pred_ids = logits.argmax(-1)
# print(model.decode(pred_ids[0]))


# from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
# import torchaudio

# # Load model + phoneme‐CTC processor
# model = Wav2Vec2ForCTC.from_pretrained("facebook/wav2vec2-base-960h-phoneme", use_auth_token=True)
# processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base-960h-phoneme", use_auth_token=True)

# # Read audio
# speech, sr = torchaudio.load("phone.wav")

# # Preprocess (feature‐extract + tokenization)
# inputs = processor(speech.squeeze().numpy(), sampling_rate=sr, return_tensors="pt")

# # Forward + decode
# with torch.no_grad():
#     logits = model(**inputs).logits
# pred_ids = logits.argmax(-1)

# # This will give you the phoneme sequence
# phonemes = processor.batch_decode(pred_ids, group_tokens=False)[0]
# print(phonemes)


# from transformers import Wav2Vec2ForCTC, Wav2Vec2FeatureExtractor, Wav2Vec2PhonemeCTCTokenizer

# model = Wav2Vec2ForCTC.from_pretrained("facebook/wav2vec2-base-960h-phoneme")
# feat = Wav2Vec2FeatureExtractor.from_pretrained("facebook/wav2vec2-base-960h-phoneme")
# tokenizer = Wav2Vec2PhonemeCTCTokenizer.from_pretrained("facebook/wav2vec2-base-960h-phoneme")

# inputs = feat(speech.squeeze().numpy(), sampling_rate=sr, return_tensors="pt")
# with torch.no_grad():
#     logits = model(**inputs).logits
# pred_ids = logits.argmax(-1)
# phonemes = tokenizer.decode(pred_ids[0])


# from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
# import torchaudio, torch

# model_id = "vitouphy/wav2vec2-xls-r-300m-timit-phoneme"
# model     = Wav2Vec2ForCTC.from_pretrained(model_id)
# processor = Wav2Vec2Processor.from_pretrained(model_id)

# speech, sr = torchaudio.load("C:/Users/kirup/Downloads/sample_stressed_H.wav")
# target_sr = processor.feature_extractor.sampling_rate  # =16000
# if sr != target_sr:
#     resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=target_sr)
#     speech = resampler(speech)
#     sr = target_sr
# inputs = processor(speech.squeeze().numpy(), sampling_rate=sr, return_tensors="pt")

# with torch.no_grad():
#     logits = model(**inputs).logits
# pred_ids = logits.argmax(-1)

# phoneme_seq = processor.batch_decode(pred_ids, group_tokens=False)[0]
# print(phoneme_seq)




# from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
# import torchaudio, torch

# model_id = "facebook/wav2vec2-lv-60-espeak-cv-ft"
# model     = Wav2Vec2ForCTC.from_pretrained(model_id)
# processor = Wav2Vec2Processor.from_pretrained(model_id)

# speech, sr = torchaudio.load("phone.wav")
# inputs = processor(speech.squeeze().numpy(), sampling_rate=sr, return_tensors="pt")

# with torch.no_grad():
#     logits = model(**inputs).logits
# pred_ids = logits.argmax(-1)

# phoneme_seq = processor.batch_decode(pred_ids, group_tokens=False)[0]
# print(phoneme_seq)

from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
import torchaudio, torch

# This one outputs English text directly
model_id  = "vitouphy/wav2vec2-xls-r-300m-phoneme"
model     = Wav2Vec2ForCTC.from_pretrained(model_id)
processor = Wav2Vec2Processor.from_pretrained(model_id)

speech, sr = torchaudio.load("C:/Users/kirup/Downloads/sample_stressed_H.wav")
# resample to 16 kHz if needed...
if sr != processor.feature_extractor.sampling_rate:
    resampler = torchaudio.transforms.Resample(sr, processor.feature_extractor.sampling_rate)
    speech = resampler(speech)
    sr = processor.feature_extractor.sampling_rate

inputs = processor(speech.squeeze().numpy(), sampling_rate=sr, return_tensors="pt")
with torch.no_grad():
    logits = model(**inputs).logits
pred_ids = logits.argmax(-1)

# This will be plain English text:
transcript = processor.batch_decode(pred_ids,group_tokens = False)[0]
print(transcript)
