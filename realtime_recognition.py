import cv2
import numpy as np
from PIL import Image
from mtcnn.mtcnn import MTCNN
import tensorflow as tf
import tensorflow_hub as hub
import joblib
import os

def get_embedding(model_hub, face_pixels):
    """Get face embedding using the TensorFlow Hub MobileNetV2 model."""
    face = face_pixels.astype('float32')
    face = face / 255.0  # Normalize pixel values to [0, 1]
    sample = np.expand_dims(face, axis=0)
    embedding = model_hub(sample)
    return embedding.numpy()[0]

def main():
    # Check if required files exist
    required_files = [
        'data/svm_face_recognizer.pkl',
        'data/label_encoder.pkl',
        'data/normalizer.pkl'
    ]
    for file in required_files:
        if not os.path.exists(file):
            print(f"Error: Required file {file} not found!")
            print("Please run train_facenet.py first to train the model.")
            return
    # Load models
    print("Loading models...")
    try:
        # Load MobileNetV2 model from TensorFlow Hub
        model_hub = hub.load('https://tfhub.dev/google/tf2-preview/mobilenet_v2/feature_vector/4')
        model = joblib.load('data/svm_face_recognizer.pkl')
        out_encoder = joblib.load('data/label_encoder.pkl')
        in_encoder = joblib.load('data/normalizer.pkl')
    except Exception as e:
        print(f"Error loading models: {str(e)}")
        return
    # Initialize face detector
    detector = MTCNN()
    # Initialize webcam
    print("Starting webcam...")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam!")
        return
    print("Press 'q' to quit.")
    frame_count = 0
    process_interval = 5  # Process every 5th frame
    faces = []
    processed_faces = []
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Could not read frame from webcam!")
            break
        frame_count += 1
        # Only process every Nth frame for face detection/recognition
        if frame_count % process_interval == 0:
            # Resize frame for faster face detection
            scale_factor = 0.5
            small_frame = cv2.resize(frame, (0, 0), fx=scale_factor, fy=scale_factor)
            faces = detector.detect_faces(small_frame)
            processed_faces = []
            for face in faces:
                x1, y1, width, height = face['box']
                x1, y1 = abs(x1), abs(y1)
                x2, y2 = x1 + width, y1 + height
                # Scale coordinates back to original frame size
                x1 = int(x1 / scale_factor)
                y1 = int(y1 / scale_factor)
                x2 = int(x2 / scale_factor)
                y2 = int(y2 / scale_factor)
                face_crop = frame[y1:y2, x1:x2]
                if face_crop.shape[0] == 0 or face_crop.shape[1] == 0:
                    continue
                image = Image.fromarray(face_crop)
                image = image.resize((224, 224))  # MobileNetV2 expects 224x224
                face_array = np.asarray(image)
                try:
                    embedding = get_embedding(model_hub, face_array)
                    embedding = in_encoder.transform([embedding])
                    yhat_class = model.predict(embedding)
                    yhat_prob = model.predict_proba(embedding)
                    class_index = yhat_class[0]
                    class_probability = yhat_prob[0, class_index] * 100
                    predict_name = out_encoder.inverse_transform([class_index])[0]
                    if class_probability > 45:
                        label = f'{predict_name} ({class_probability:.2f}%)'
                        color = (0, 255, 0)
                    else:
                        label = 'Unknown'
                        color = (0, 0, 255)
                    processed_faces.append((x1, y1, x2, y2, label, color))
                except Exception as e:
                    print(f"Error processing face: {str(e)}")
                    continue
        # Draw rectangles and labels for last processed faces
        for x1, y1, x2, y2, label, color in processed_faces:
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.imshow('Real-time Face Recognition', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()