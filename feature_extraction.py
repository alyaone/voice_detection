import librosa
import numpy as np

def extract_features(signal, sr):

    mfcc = librosa.feature.mfcc(y=signal, sr=sr, n_mfcc=40)

    mfcc_mean = np.mean(mfcc, axis=1)
    mfcc_std = np.std(mfcc, axis=1)

    features = np.concatenate((mfcc_mean, mfcc_std))

    return features