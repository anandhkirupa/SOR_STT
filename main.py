from fastapi import FastAPI, File, UploadFile, Response
import tempfile
import shutil
import os
import whisperx
import torch
import traceback
from fastapi.responses import JSONResponse

app = FastAPI()

# Load ASR model and alignment model once at startup
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
ASR_MODEL = whisperx.load_model("small", device=DEVICE, compute_type = "float32")  # or "medium"/"large" for accuracy
ALIGN_MODEL, ALIGN_METADATA = whisperx.load_align_model(language_code="en", device=DEVICE, model_name="vitouphy/wav2vec2-xls-r-300m-timit-phoneme")

@app.post("/transcribe")
async def transcribe_audio(file: UploadFile = File(...)):
    # Save incoming audio file
    with tempfile.NamedTemporaryFile(delete=False, suffix=file.filename[-4:]) as tmp:
        shutil.copyfileobj(file.file, tmp)
        audio_path = tmp.name

    try:
        # Transcribe audio with WhisperX (ASR, with VAD)
        asr_result = ASR_MODEL.transcribe(audio_path, batch_size=8, language="en")

        # Align for phoneme-level info
        segments = []
        for seg in asr_result["segments"]:
            segments.append({"text": seg["text"], "start": seg["start"], "end": seg["end"]})
            
        print("ALIGN_MODEL:", type(ALIGN_MODEL))
        print("ALIGN_METADATA:", type(ALIGN_METADATA))
        print("First segment:", segments[0] if segments else None)


        aligned = whisperx.align(
            segments, ALIGN_MODEL, ALIGN_METADATA, audio_path,
            device=DEVICE, return_char_alignments=False
        )
        print("Aligned output:", aligned)
        # Format output for client
        words_out = []
        for seg in aligned["segments"]:
            for w in seg["words"]:
                word_entry = {
                    "word": w.get("word"),
                    "start": w.get("start"),
                    "end": w.get("end"),
                    "phones": w.get("phones", [])  # e.g., [{'phone': 'B', 'start':..., 'end':...}, ...]
                }
                words_out.append(word_entry)

        # Final transcript as single string
        full_text = " ".join(w["word"] for w in words_out)

        return {
            "text": full_text,
            "words": words_out,
        }
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={
                "error": str(e),
                "traceback": traceback.format_exc()
            }
        )
    finally:
        # Clean up temp audio file
        try:
            os.remove(audio_path)
        except Exception:
            pass
