import os
import numpy as np
from PIL import Image
from mtcnn.mtcnn import MTCNN
import tensorflow as tf
import tensorflow_hub as hub
from sklearn.preprocessing import Normalizer, LabelEncoder
from sklearn.svm import SVC
import joblib
import cv2

def extract_face(filename, required_size=(224, 224)):
    """Extract a single face from a given image file."""
    try:
        image = Image.open(filename)
        image = image.convert('RGB')
        pixels = np.asarray(image)
        detector = MTCNN()
        results = detector.detect_faces(pixels)
        
        print(f"MTCNN results for {filename}: {results}") # Debugging line
        
        if not results:
            print(f"No face detected in {filename}")
            return None
            
        x1, y1, width, height = results[0]['box']
        x1, y1 = abs(x1), abs(y1)
        x2, y2 = x1 + width, y1 + height
        face = pixels[y1:y2, x1:x2]
        image = Image.fromarray(face)
        image = image.resize(required_size)
        return np.asarray(image)
    except Exception as e:
        print(f"Error processing {filename}: {str(e)}")
        return None

def load_faces(directory):
    """Load all faces from a directory."""
    faces = []
    for filename in os.listdir(directory):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            path = os.path.join(directory, filename)
            face = extract_face(path)
            if face is not None:
                faces.append(face)
                print(f"Successfully extracted and added face from {filename}") # Debugging line
    return faces

def load_dataset(directory):
    """Load dataset from directory structure."""
    X, y = [], []
    for subdir in os.listdir(directory):
        path = os.path.join(directory, subdir)
        if not os.path.isdir(path):
            continue
        print(f"Processing directory: {subdir}")
        faces = load_faces(path)
        print(f"load_faces returned {len(faces)} faces for {subdir}") # Debugging line
        if len(faces) == 0:
            print(f"Warning: No faces found in {subdir}")
            continue
        labels = [subdir] * len(faces)
        X.extend(faces)
        y.extend(labels)
        print(f"Loaded {len(faces)} faces for class: {subdir}")
    return np.asarray(X), np.asarray(y)

def get_embedding(model, face):
    """Get face embedding using the model."""
    # Preprocess the face
    face = face.astype('float32')
    face = face / 255.0  # Normalize pixel values to [0, 1]
    face = np.expand_dims(face, axis=0)
    
    # Get embedding
    embedding = model(face)
    return embedding.numpy()[0]

def main():
    # Create data directory if it doesn't exist
    if not os.path.exists('data'):
        os.makedirs('data')
    
    # Load model from TensorFlow Hub
    print("Loading face recognition model...")
    try:
        model = hub.load('https://tfhub.dev/google/tf2-preview/mobilenet_v2/feature_vector/4')
        print("Model loaded successfully!")
    except Exception as e:
        print(f"Error loading model: {str(e)}")
        return
    
    # Load dataset
    print("Loading dataset...")
    trainX, trainy = load_dataset('data')  # Use 'data' directory
    
    if len(trainX) == 0:
        print("No faces found in the dataset. Please check your images.")
        return
    
    # Save raw faces dataset
    print("Saving raw faces dataset...")
    np.savez_compressed('data/faces-dataset.npz', trainX, trainy)
    
    # Generate embeddings
    print("Generating face embeddings...")
    embeddedX = []
    for i, face in enumerate(trainX):
        print(f"Processing face {i+1}/{len(trainX)}")
        embedding = get_embedding(model, face)
        embeddedX.append(embedding)
    embeddedX = np.asarray(embeddedX)
    
    # Save embeddings
    print("Saving embeddings...")
    np.savez_compressed('data/face-embeddings.npz', embeddedX, trainy)
    
    # Normalize and encode
    print("Training classifier...")
    in_encoder = Normalizer()
    X_norm = in_encoder.transform(embeddedX)
    
    out_encoder = LabelEncoder()
    y_enc = out_encoder.fit_transform(trainy)
    
    # Train SVM classifier
    model = SVC(kernel='linear', probability=True)
    model.fit(X_norm, y_enc)
    
    # Save models
    print("Saving models...")
    joblib.dump(model, 'data/svm_face_recognizer.pkl')
    joblib.dump(out_encoder, 'data/label_encoder.pkl')
    joblib.dump(in_encoder, 'data/normalizer.pkl')
    
    print("Training complete!")

if __name__ == "__main__":
    main() 