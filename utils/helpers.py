import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import os

# Emotion labels
EMOTIONS = {
    0: 'Angry 😠',
    1: 'Disgust 🤢', 
    2: 'Fear 😨',
    3: 'Happy 😊',
    4: 'Sad 😢',
    5: 'Surprise 😲',
    6: 'Neutral 😐'
}

class EmotionDetector:
    def __init__(self, model_path='model/best_emotion_model.h5'):  # ← Changed to use best model
        print(f"🚀 Loading model from: {model_path}")
        
        # Verify file exists and is not empty
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        file_size = os.path.getsize(model_path)
        if file_size == 0:
            raise ValueError(f"Model file is empty: {model_path}")
        
        print(f"✅ Model file size: {file_size} bytes")
        
        # Load model
        try:
            self.model = load_model(model_path)
            print("✅ Model loaded successfully!")
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            raise
        
        # Load face detector
        try:
            self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            print("✅ Face detector loaded successfully!")
        except Exception as e:
            print(f"❌ Error loading face detector: {e}")
            self.face_cascade = None
    
    def detect_faces(self, image):
        """Detect faces in an image"""
        if self.face_cascade is None:
            height, width = image.shape[:2]
            return [(0, 0, width, height)], cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )
        
        if len(faces) == 0:
            height, width = image.shape[:2]
            faces = [(0, 0, width, height)]
            
        return faces, gray
    
    def preprocess_face(self, face_roi):
        """Preprocess face for emotion prediction"""
        face_roi = cv2.resize(face_roi, (48, 48))
        face_roi = face_roi.astype('float32') / 255.0
        face_roi = np.expand_dims(face_roi, axis=0)
        face_roi = np.expand_dims(face_roi, axis=-1)
        return face_roi
    
    def predict_emotion(self, image):
        """Predict emotion from image"""
        faces, gray = self.detect_faces(image)
        results = []
        
        for (x, y, w, h) in faces:
            face_roi = gray[y:y+h, x:x+w]
            processed_face = self.preprocess_face(face_roi)
            
            predictions = self.model.predict(processed_face, verbose=0)
            emotion_idx = np.argmax(predictions[0])
            emotion = EMOTIONS.get(emotion_idx, 'Unknown')
            confidence = float(predictions[0][emotion_idx])
            
            results.append({
                'bbox': (x, y, w, h),
                'emotion': emotion,
                'confidence': confidence,
                'all_predictions': predictions[0].tolist()
            })
        
        return results
    
    def draw_predictions(self, image, results):
        """Draw bounding boxes and emotion labels on image"""
        output_image = image.copy()
        
        for result in results:
            x, y, w, h = result['bbox']
            emotion = result['emotion']
            confidence = result['confidence']
            
            # Choose color based on emotion
            color_map = {
                'Angry 😠': (0, 0, 255),      # Red
                'Happy 😊': (0, 255, 0),      # Green  
                'Sad 😢': (255, 0, 0),        # Blue
                'Surprise 😲': (0, 255, 255), # Yellow
                'Neutral 😐': (128, 128, 128), # Gray
                'Fear 😨': (255, 0, 255),     # Magenta
                'Disgust 🤢': (0, 128, 128)   # Olive
            }
            
            color = color_map.get(emotion, (0, 255, 0))
            
            # Draw bounding box
            cv2.rectangle(output_image, (x, y), (x+w, y+h), color, 3)
            
            # Draw label
            label = f"{emotion}: {confidence:.2f}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            
            # Ensure label doesn't go above image
            label_y = max(y - 10, label_size[1] + 10)
            cv2.rectangle(output_image, 
                         (x, label_y - label_size[1] - 10), 
                         (x + label_size[0], label_y), 
                         color, -1)
            cv2.putText(output_image, label, 
                       (x, label_y - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        return output_image