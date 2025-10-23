from fastapi import FastAPI, File, UploadFile
import tempfile, shutil, os
import torch
import torchaudio
import whisperx
from transformers import (
    Wav2Vec2ForCTC,
    Wav2Vec2Processor,
    pipeline,
    AutoConfig,
    AutoFeatureExtractor,
    AutoModelForAudioClassification
)

app = FastAPI()
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# 1) Whisper ASR (for transcript)
ASR_MODEL = whisperx.load_model("small", device=DEVICE, compute_type="float32")

# 2) Phoneme‐recognizer for **native** English (ARPABET)
PHON_NATIVE_ID = "vitouphy/wav2vec2-xls-r-300m-timit-phoneme"
phon_native_model = Wav2Vec2ForCTC.from_pretrained(PHON_NATIVE_ID).to(DEVICE)
phon_native_proc  = Wav2Vec2Processor.from_pretrained(PHON_NATIVE_ID)

# 3) Phoneme‐recognizer for **L2** English
PHON_L2_ID = "mrrubino/wav2vec2-large-xlsr-53-l2-arctic-phoneme"
phon_l2_model = Wav2Vec2ForCTC.from_pretrained(PHON_L2_ID).to(DEVICE)
phon_l2_proc  = Wav2Vec2Processor.from_pretrained(PHON_L2_ID)

# placeholders for our accent pipelines
accent_native = None
accent_l2    = None

@app.on_event("startup")
async def load_accent_models():
    global accent_native, accent_l2

    # ----- native‐English accent model -----
    try:
        cfg  = AutoConfig.from_pretrained(
            "Jzuluaga/accent-id-commonaccent_ecapa",
            trust_remote_code=True
        )
        feat = AutoFeatureExtractor.from_pretrained(
            "Jzuluaga/accent-id-commonaccent_ecapa",
            trust_remote_code=True
        )
        mdl  = AutoModelForAudioClassification.from_pretrained(
            "Jzuluaga/accent-id-commonaccent_ecapa",
            config=cfg,
            trust_remote_code=True
        ).to(DEVICE)

        accent_native = pipeline(
            "audio-classification",
            model=mdl,
            feature_extractor=feat,
            device=0 if DEVICE=="cuda" else -1
        )
        print("loaded native accent model")
    except Exception as e:
        print("failed to load native accent model:", e)

    # ----- L2 English accent model -----
    try:
        cfg2  = AutoConfig.from_pretrained(
            "kaysrubio/accent-id-distilhubert-finetuned-l2-arctic2",
            trust_remote_code=True
        )
        feat2 = AutoFeatureExtractor.from_pretrained(
            "kaysrubio/accent-id-distilhubert-finetuned-l2-arctic2",
            trust_remote_code=True
        )
        mdl2  = AutoModelForAudioClassification.from_pretrained(
            "kaysrubio/accent-id-distilhubert-finetuned-l2-arctic2",
            config=cfg2,
            trust_remote_code=True
        ).to(DEVICE)

        accent_l2 = pipeline(
            "audio-classification",
            model=mdl2,
            feature_extractor=feat2,
            device=0 if DEVICE=="cuda" else -1
        )
        print("loaded L2 accent model")
    except Exception as e:
        print("failed to load L2 accent model:", e)

def load_and_resample(path, target_sr):
    wav, sr = torchaudio.load(path)
    if sr != target_sr:
        wav = torchaudio.transforms.Resample(sr, target_sr)(wav)
        sr = target_sr
    return wav.squeeze(0).cpu().numpy(), sr

@app.post("/transcribe")
async def transcribe_audio(file: UploadFile = File(...)):
    # save to temp file
    with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(file.filename)[1]) as tmp:
        shutil.copyfileobj(file.file, tmp)
        audio_path = tmp.name

    try:
        # ---- 1) Whisper ASR ----
        asr_result = ASR_MODEL.transcribe(audio_path, batch_size=8, language="en")
        segments = asr_result["segments"]
        transcript = " ".join(seg["text"] for seg in segments)

        # ---- 2) Raw audio → phonemes & accents ----
        # load 16 kHz audio for all HF models
        target_sr = phon_native_proc.feature_extractor.sampling_rate  # 16000
        audio, sr = load_and_resample(audio_path, target_sr)

        # native English phonemes
        inputs_nat = phon_native_proc(audio, sampling_rate=sr, return_tensors="pt", padding=True).to(DEVICE)
        with torch.no_grad():
            logits = phon_native_model(**inputs_nat).logits
        ids = logits.argmax(-1)
        phonemes_native = phon_native_proc.batch_decode(ids, group_tokens=False)[0]

        # L2 English phonemes
        inputs_l2 = phon_l2_proc(audio, sampling_rate=sr, return_tensors="pt", padding=True).to(DEVICE)
        with torch.no_grad():
            logits = phon_l2_model(**inputs_l2).logits
        ids = logits.argmax(-1)
        phonemes_l2 = phon_l2_proc.batch_decode(ids, group_tokens=False)[0]

        if accent_native is not None:
            accent_native_pred = accent_native(audio_path)
        else:
            accent_native_pred = None

        if accent_l2 is not None:
            accent_l2_pred = accent_l2(audio_path)
        else:
            accent_l2_pred = None

        return {
            "text": transcript,
            "phonemes_native": phonemes_native,
            "phonemes_l2": phonemes_l2,
            "accent_native": accent_native_pred,
            "accent_l2": accent_l2_pred,
            "segments": segments,
        }
    finally:
        os.remove(audio_path)
