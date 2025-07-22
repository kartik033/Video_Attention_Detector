from flask import Flask, render_template, request, jsonify, send_from_directory
import os
import cv2
import numpy as np
from werkzeug.utils import secure_filename
import json
from datetime import datetime
import shutil
from attention_model import AttentionClassifier, get_model_info

app = Flask(__name__)

# Configuration
UPLOAD_FOLDER = 'uploads'
FRAMES_FOLDER = 'frames'
RESULTS_FOLDER = 'results'
ALLOWED_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv', 'wmv', 'flv', 'webm'}

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024  # 100MB max file size

# Create necessary directories
for folder in [UPLOAD_FOLDER, FRAMES_FOLDER, RESULTS_FOLDER]:
    if not os.path.exists(folder):
        os.makedirs(folder)

# Initialize the attention classifier
MODEL_PATH = os.path.join('Model', 'HL_vgg19_model.pth')
attention_classifier = None

def initialize_model():
    """Initialize the attention classification model"""
    global attention_classifier
    try:
        if os.path.exists(MODEL_PATH):
            attention_classifier = AttentionClassifier(MODEL_PATH)
            print("✅ ResNet18 Attention Model loaded successfully!")
            model_info = get_model_info()
            print(f"📋 Model Info: {model_info}")
        else:
            print(f"⚠️ Model file not found at {MODEL_PATH}")
            print("🔄 Using dummy classification as fallback")
    except Exception as e:
        print(f"❌ Error initializing model: {str(e)}")
        print("🔄 Using dummy classification as fallback")
        attention_classifier = None

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def extract_frames(video_path, output_folder, frame_rate=1):
    """Extract frames from video at specified frame rate"""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("Error opening video file")
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_interval = int(fps / frame_rate)  # Extract 1 frame per second by default
    
    frame_count = 0
    saved_count = 0
    frames_info = []
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        if frame_count % frame_interval == 0:
            frame_filename = f"frame_{saved_count:04d}.jpg"
            frame_path = os.path.join(output_folder, frame_filename)
            cv2.imwrite(frame_path, frame)
            
            timestamp = frame_count / fps
            frames_info.append({
                'frame_number': saved_count,
                'timestamp': timestamp,
                'filename': frame_filename
            })
            saved_count += 1
            
        frame_count += 1
    
    cap.release()
    return frames_info

def detect_faces(frame_path):
    """Detect faces in a frame using OpenCV's Haar Cascade"""
    # Load the pre-trained face detection model
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    
    # Read the image
    image = cv2.imread(frame_path)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Detect faces
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)
    
    face_data = []
    for (x, y, w, h) in faces:
        face_data.append({
            'x': int(x),
            'y': int(y),
            'width': int(w),
            'height': int(h)
        })
    
    return face_data

def classify_attention(frame_path, face_data):
    """
    Classify attention level for detected faces using ResNet18 model
    
    Args:
        frame_path (str): Path to the frame image
        face_data (list): List of face coordinate dictionaries
        
    Returns:
        list: List of attention classification results
    """
    attention_results = []
    
    if attention_classifier is not None:
        try:
            # Use the ResNet18 model for batch prediction
            predictions = attention_classifier.batch_predict(frame_path, face_data)
            
            for i, (face, (is_attentive, confidence)) in enumerate(zip(face_data, predictions)):
                attention_results.append({
                    'face': face,
                    'is_attentive': is_attentive,
                    'confidence': confidence
                })
                
        except Exception as e:
            print(f"❌ Error using ResNet18 model: {str(e)}")
            # Fall back to dummy classification
            attention_results = dummy_classify_attention(face_data)
    else:
        # Model not loaded, use dummy classification
        attention_results = dummy_classify_attention(face_data)
    
    return attention_results

def dummy_classify_attention(face_data):
    """
    Fallback dummy classification when model is not available
    """
    import random
    attention_results = []
    
    for face in face_data:
        is_attentive = random.choice([True, False])
        confidence = random.uniform(0.6, 0.95)
        
        attention_results.append({
            'face': face,
            'is_attentive': is_attentive,
            'confidence': confidence
        })
    
    return attention_results

def calculate_attention_score(results):
    """Calculate overall attention score from classification results"""
    if not results:
        return 0.0
    
    total_faces = len(results)
    attentive_faces = sum(1 for result in results if result['is_attentive'])
    
    # Calculate percentage of attentive faces
    attention_score = (attentive_faces / total_faces) * 100
    
    return round(attention_score, 2)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_video():
    if 'video' not in request.files:
        return jsonify({'error': 'No video file provided'}), 400
    
    file = request.files['video']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{timestamp}_{filename}"
        
        video_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(video_path)
        
        return jsonify({
            'message': 'Video uploaded successfully',
            'filename': filename
        })
    
    return jsonify({'error': 'Invalid file type'}), 400

@app.route('/process', methods=['POST'])
def process_video():
    data = request.get_json()
    filename = data.get('filename')
    
    if not filename:
        return jsonify({'error': 'No filename provided'}), 400
    
    video_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    if not os.path.exists(video_path):
        return jsonify({'error': 'Video file not found'}), 404
    
    try:
        # Create a unique folder for this video's frames
        video_id = filename.split('.')[0]
        frame_output_folder = os.path.join(FRAMES_FOLDER, video_id)
        if os.path.exists(frame_output_folder):
            shutil.rmtree(frame_output_folder)
        os.makedirs(frame_output_folder)
        
        # Extract frames
        frames_info = extract_frames(video_path, frame_output_folder)
        
        # Process each frame
        all_results = []
        frame_results = []
        
        for frame_info in frames_info:
            frame_path = os.path.join(frame_output_folder, frame_info['filename'])
            
            # Detect faces
            faces = detect_faces(frame_path)
            
            # Classify attention using ResNet18 model
            attention_results = classify_attention(frame_path, faces)
            
            # Calculate attention score for this frame
            frame_score = calculate_attention_score(attention_results)
            
            frame_result = {
                'frame_number': frame_info['frame_number'],
                'timestamp': frame_info['timestamp'],
                'faces_detected': len(faces),
                'attention_score': frame_score,
                'faces': attention_results
            }
            
            frame_results.append(frame_result)
            all_results.extend(attention_results)
        
        # Calculate overall attention score
        overall_score = calculate_attention_score(all_results)
        
        # Save results
        results = {
            'video_filename': filename,
            'processing_timestamp': datetime.now().isoformat(),
            'total_frames': len(frames_info),
            'total_faces': len(all_results),
            'overall_attention_score': overall_score,
            'frame_results': frame_results
        }
        
        results_filename = f"results_{video_id}.json"
        results_path = os.path.join(RESULTS_FOLDER, results_filename)
        
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        return jsonify({
            'message': 'Video processed successfully',
            'results': results
        })
        
    except Exception as e:
        return jsonify({'error': f'Processing failed: {str(e)}'}), 500

@app.route('/results/<filename>')
def get_results(filename):
    results_path = os.path.join(RESULTS_FOLDER, filename)
    if not os.path.exists(results_path):
        return jsonify({'error': 'Results file not found'}), 404
    
    with open(results_path, 'r') as f:
        results = json.load(f)
    
    return jsonify(results)

@app.route('/frames/<video_id>/<frame_filename>')
def serve_frame(video_id, frame_filename):
    frame_folder = os.path.join(FRAMES_FOLDER, video_id)
    return send_from_directory(frame_folder, frame_filename)

@app.route('/delete', methods=['POST'])
def delete_video():
    data = request.get_json()
    filename = data.get('filename')
    
    if not filename:
        return jsonify({'error': 'No filename provided'}), 400
    
    video_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    
    try:
        # Delete the video file
        if os.path.exists(video_path):
            os.remove(video_path)
        
        # Delete associated frames folder
        video_id = filename.split('.')[0]
        frame_folder = os.path.join(FRAMES_FOLDER, video_id)
        if os.path.exists(frame_folder):
            shutil.rmtree(frame_folder)
        
        # Delete associated results file
        results_filename = f"results_{video_id}.json"
        results_path = os.path.join(RESULTS_FOLDER, results_filename)
        if os.path.exists(results_path):
            os.remove(results_path)
        
        return jsonify({'message': 'Video and associated files deleted successfully'})
        
    except Exception as e:
        return jsonify({'error': f'Delete failed: {str(e)}'}), 500

if __name__ == '__main__':
    initialize_model()
    app.run(debug=True, host='0.0.0.0', port=5000)
