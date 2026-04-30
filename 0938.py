# Project 938. Multi-Modal Dialogue System (Legacy Implementation)
# 
# This file contains the original implementation for reference.
# The modern implementation is now in the src/ directory with proper structure.
#
# To use the modern system, run:
# - python main.py (basic usage)
# - python scripts/train.py (training)
# - python scripts/evaluate.py (evaluation)
# - streamlit run demo/streamlit_demo.py (interactive demo)
#
# For more information, see README.md

import warnings
warnings.warn(
    "This is the legacy implementation. Please use the modern system in src/ directory. "
    "Run 'python main.py' for the updated version.",
    DeprecationWarning,
    stacklevel=2
)

# Legacy implementation (kept for reference)
import numpy as np
import cv2
from PIL import Image
from transformers import pipeline

def legacy_speech_to_text(audio_file):
    """Legacy speech-to-text function."""
    try:
        import librosa
        audio, sr = librosa.load(audio_file, sr=16000)
        # Simple placeholder - in practice you'd use a proper ASR model
        return "Transcribed speech text"
    except ImportError:
        return "Audio processing not available"

def legacy_detect_faces_in_image(image_path):
    """Legacy face detection function."""
    try:
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        image = cv2.imread(image_path)
        if image is None:
            return 0
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 4)
        return len(faces)
    except Exception:
        return 0

def legacy_dialogue_generation(text):
    """Legacy dialogue generation."""
    try:
        dialogue_pipeline = pipeline("conversational", model="facebook/blenderbot-400M-distill")
        response = dialogue_pipeline(text)
        return response[0]['generated_text']
    except Exception:
        return "Dialogue generation not available"

# Example usage (legacy)
if __name__ == "__main__":
    print("Legacy Multi-Modal Dialogue System")
    print("=" * 40)
    print("This is the original implementation.")
    print("For the modern system, please run: python main.py")
    print()
    
    # Example with dummy data
    spoken_text = legacy_speech_to_text("dummy_audio.wav")
    print(f"Spoken Text: {spoken_text}")
    
    face_count = legacy_detect_faces_in_image("dummy_image.jpg")
    print(f"Number of Faces Detected: {face_count}")
    
    response_text = f"User said: {spoken_text}. Detected {face_count} faces in the image."
    response = legacy_dialogue_generation(response_text)
    print(f"Dialogue Response: {response}")