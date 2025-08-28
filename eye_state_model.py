import os
import urllib.request
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
import cv2

MODEL_URL = 'https://github.com/Hisarli/eye-blink-detection-tf/raw/main/models/eye_state_cnn.h5'
MODEL_PATH = 'Model/eye_state_cnn.h5'

# Download model weights if not present
def download_eye_model():
    os.makedirs('Model', exist_ok=True)
    if not os.path.exists(MODEL_PATH):
        print('Downloading eye state model...')
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print('Download complete.')
    else:
        print('Eye state model already exists.')

def load_eye_state_model():
    download_eye_model()
    return load_model(MODEL_PATH)

def preprocess_eye(eye_img):
    # Resize to 24x24, grayscale, normalize
    eye_img = cv2.cvtColor(eye_img, cv2.COLOR_BGR2GRAY)
    eye_img = cv2.resize(eye_img, (24, 24))
    eye_img = eye_img.astype('float32') / 255.0
    eye_img = img_to_array(eye_img)
    eye_img = np.expand_dims(eye_img, axis=0)
    return eye_img

def predict_eye_state(model, eye_img):
    processed = preprocess_eye(eye_img)
    pred = model.predict(processed)
    return 'open' if pred[0][0] > 0.5 else 'closed' 