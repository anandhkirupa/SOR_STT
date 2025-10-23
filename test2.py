from fastapi import FastAPI, File, UploadFile
import tempfile, shutil, os, torch
import whisperx
from g2p_en import G2p

app = FastAPI()
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
ASR_MODEL = whisperx.load_model("small", device=DEVICE, compute_type="float32")
g2p = G2p()

@app.post("/transcribe")
async def transcribe_audio(file: UploadFile = File(...)):
    with tempfile.NamedTemporaryFile(delete=False, suffix=file.filename[-4:]) as tmp:
        shutil.copyfileobj(file.file, tmp)
        audio_path = tmp.name

    try:
        asr_result = ASR_MODEL.transcribe(audio_path, batch_size=8, language="en")
        print(asr_result)
        text = " ".join([seg["text"] for seg in asr_result["segments"]])
        words = text.split()
        word2phones = {w: g2p(w) for w in words}
        # Optionally, flatten to a single phoneme string:
        phoneme_seq = " ".join(sum(word2phones.values(), []))
        return {
            "text": text,
            "phonemes": phoneme_seq,
            "word_to_phonemes": word2phones
        }
    finally:
        try: os.remove(audio_path)
        except Exception: pass
