import joblib
from load_audio import load_audio
from feature_extraction import extract_features

# ======================
# Load model dan scaler
# ======================
model = joblib.load("voice_model.pkl")
scaler = joblib.load("scaler.pkl")

# ======================
# Pilih audio yang ingin diuji
# ======================
audio_file = "test.wav"

# ======================
# Load audio
# ======================
signal, sr = load_audio(audio_file)

# ======================
# Extract feature
# ======================
features = extract_features(signal, sr)

# ubah ke bentuk array
features = [features]

# normalisasi
features = scaler.transform(features)

# ======================
# Prediksi
# ======================
prediction = model.predict(features)

print("Predicted word:", prediction[0])
