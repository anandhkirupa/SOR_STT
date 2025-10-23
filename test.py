import requests

audio_path = "D:/Kirupa/SOR/phone.mp3"
with open(audio_path, "rb") as f:
    resp = requests.post(
        "http://localhost:8000/transcribe",
        files={"file": ("audio.mp3", f, "audio/mp3")}
    )

print("Status code:", resp.status_code)
print("Raw response:", resp.text)  
try:
    print(resp.json())
except Exception as e:
    print("Could not decode JSON:", e)
