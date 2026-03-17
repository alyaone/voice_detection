import sounddevice as sd
from scipy.io.wavfile import write
import joblib

from load_audio import load_audio
from feature_extraction import extract_features

# load model
model = joblib.load("voice_model.pkl")
scaler = joblib.load("scaler.pkl")

samplerate = 16000
duration = 2

print("Ucapkan kata...")

audio = sd.rec(int(duration * samplerate),
               samplerate=samplerate,
               channels=1)

sd.wait()

write("test.wav", samplerate, audio)

# load audio
signal, sr = load_audio("test.wav")

# extract feature
features = extract_features(signal, sr)

features = [features]
features = scaler.transform(features)

# predict
prediction = model.predict(features)

print("Predicted word:", prediction[0])