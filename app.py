from flask import Flask, render_template, request, jsonify
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from datetime import datetime
import sqlite3
import base64
import os

app = Flask(__name__)

# Load pre-trained emotion detection model
model = load_model('emotion_model.h5')
emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

# Load face cascade for face detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')


# Initialize database
def init_db():
    conn = sqlite3.connect('emotions.db')
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS detections
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  name TEXT,
                  emotion TEXT,
                  confidence REAL,
                  timestamp TEXT,
                  image_data BLOB)''')
    conn.commit()
    conn.close()


init_db()


def preprocess_face(face_img):
    """Preprocess face image for model prediction"""
    face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
    face_img = cv2.resize(face_img, (48, 48))
    face_img = face_img.astype('float32') / 255.0
    face_img = np.expand_dims(face_img, axis=0)
    face_img = np.expand_dims(face_img, axis=-1)
    return face_img


def save_to_database(name, emotion, confidence, image_data):
    """Save detection result to database"""
    conn = sqlite3.connect('emotions.db')
    c = conn.cursor()
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    c.execute("INSERT INTO detections (name, emotion, confidence, timestamp, image_data) VALUES (?, ?, ?, ?, ?)",
              (name, emotion, confidence, timestamp, image_data))
    conn.commit()
    conn.close()


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/detect', methods=['POST'])
def detect_emotion():
    try:
        # Get user name
        name = request.form.get('name', 'Anonymous')

        # Check if image is uploaded or from webcam
        if 'image' in request.files:
            file = request.files['image']
            img_bytes = file.read()
        elif 'webcam_image' in request.form:
            # Decode base64 image from webcam
            img_data = request.form['webcam_image'].split(',')[1]
            img_bytes = base64.b64decode(img_data)
        else:
            return jsonify({'error': 'No image provided'}), 400

        # Convert bytes to image
        nparr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        # Detect faces
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        if len(faces) == 0:
            return jsonify({'error': 'No face detected in the image'}), 400

        # Get the first face
        (x, y, w, h) = faces[0]
        face_roi = img[y:y + h, x:x + w]

        # Preprocess and predict
        processed_face = preprocess_face(face_roi)
        predictions = model.predict(processed_face)
        emotion_idx = np.argmax(predictions[0])
        emotion = emotion_labels[emotion_idx]
        confidence = float(predictions[0][emotion_idx]) * 100

        # Save to database
        save_to_database(name, emotion, confidence, img_bytes)

        # Return result
        return jsonify({
            'emotion': emotion,
            'confidence': round(confidence, 2),
            'all_predictions': {emotion_labels[i]: round(float(predictions[0][i]) * 100, 2)
                                for i in range(len(emotion_labels))}
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/history')
def history():
    """Get detection history"""
    conn = sqlite3.connect('emotions.db')
    c = conn.cursor()
    c.execute("SELECT name, emotion, confidence, timestamp FROM detections ORDER BY timestamp DESC LIMIT 50")
    results = c.fetchall()
    conn.close()

    history_data = [{'name': r[0], 'emotion': r[1], 'confidence': r[2], 'timestamp': r[3]}
                    for r in results]
    return jsonify(history_data)


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)