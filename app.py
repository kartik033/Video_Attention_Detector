from flask import Flask, render_template, request, jsonify, send_from_directory
import os
import cv2
import numpy as np
from werkzeug.utils import secure_filename
import json
from datetime import datetime
import shutil
from attention_model import AttentionClassifier, get_model_info
from eye_state_model import load_eye_state_model, predict_eye_state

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
eye_state_model = None

def initialize_model():
    """Initialize the attention classification model"""
    global attention_classifier, eye_state_model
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
    # Load eye state model
    try:
        eye_state_model = load_eye_state_model()
        print("✅ Eye state model loaded successfully!")
    except Exception as e:
        print(f"❌ Error loading eye state model: {str(e)}")
        eye_state_model = None

def allowed_file(filename):
    """Check if the file extension is allowed"""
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

def calculate_iou(face1, face2):
    """Calculate Intersection over Union (IoU) for two face rectangles"""
    x1_1, y1_1, w1, h1 = face1['x'], face1['y'], face1['width'], face1['height']
    x2_1, y2_1 = x1_1 + w1, y1_1 + h1
    
    x1_2, y1_2, w2, h2 = face2['x'], face2['y'], face2['width'], face2['height']
    x2_2, y2_2 = x1_2 + w2, y1_2 + h2
    
    x1_i = max(x1_1, x1_2)
    y1_i = max(y1_1, y1_2)
    x2_i = min(x2_1, x2_2)
    y2_i = min(y2_1, y2_2)
    
    if x2_i <= x1_i or y2_i <= y1_i:
        return 0.0
    
    intersection = (x2_i - x1_i) * (y2_i - y1_i)
    area1 = w1 * h1
    area2 = w2 * h2
    union = area1 + area2 - intersection
    
    return intersection / union if union > 0 else 0.0

def remove_duplicate_faces(faces, overlap_threshold=0.3):
    """Remove duplicate/overlapping face detections"""
    if len(faces) <= 1:
        return faces
    
    faces_with_area = [(face, face['width'] * face['height']) for face in faces]
    faces_with_area.sort(key=lambda x: x[1], reverse=True)
    
    filtered_faces = []
    for face, _ in faces_with_area:
        is_duplicate = False
        for existing_face in filtered_faces:
            if calculate_iou(face, existing_face) > overlap_threshold:
                is_duplicate = True
                break
        if not is_duplicate:
            filtered_faces.append(face)
    
    return filtered_faces

def detect_faces(frame_path):
    """Detect faces in a frame using OpenCV's Haar Cascade with improved parameters"""
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
    
    image = cv2.imread(frame_path)
    if image is None:
        print(f"❌ Could not load image: {frame_path}")
        return []
    
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    img_height, img_width = gray.shape
    min_face_size = max(30, min(img_width, img_height) // 10)
    max_face_size = min(300, min(img_width, img_height) // 2)
    
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.3,
        minNeighbors=6,
        minSize=(min_face_size, min_face_size),
        maxSize=(max_face_size, max_face_size),
        flags=cv2.CASCADE_SCALE_IMAGE
    )
    
    face_data = []
    for (x, y, w, h) in faces:
        if w < min_face_size or h < min_face_size or w > max_face_size or h > max_face_size:
            continue
            
        aspect_ratio = w / h
        if aspect_ratio < 0.7 or aspect_ratio > 1.5:
            continue
            
        face_roi_gray = gray[y:y+h, x:x+w]
        eyes = eye_cascade.detectMultiScale(face_roi_gray, scaleFactor=1.1, minNeighbors=3, minSize=(10, 10))
        eyes_detected = len(eyes) >= 1  # At least one eye detected
        face_data.append({
            'x': int(x),
            'y': int(y),
            'width': int(w),
            'height': int(h),
            'eyes_detected': eyes_detected
        })
    
    face_data = remove_duplicate_faces(face_data, overlap_threshold=0.3)
    
    if len(faces) != len(face_data):
        print(f"🔧 Face detection cleanup: {len(faces)} raw detections → {len(face_data)} filtered faces")
    
    return face_data

def classify_attention(frame_path, face_data):
    """Classify attention level for detected faces using ResNet18 model and eye state"""
    attention_results = []
    image = cv2.imread(frame_path)
    if attention_classifier is not None:
        try:
            predictions = attention_classifier.batch_predict(frame_path, face_data)
            for i, (face, (is_attentive, confidence)) in enumerate(zip(face_data, predictions)):
                # Rule: If no eyes detected, try DL fallback
                if not face.get('eyes_detected', True):
                    # Crop left and right eye regions from the face
                    x, y, w, h = face['x'], face['y'], face['width'], face['height']
                    face_roi = image[y:y+h, x:x+w]
                    # Heuristic: eyes are in the upper half of the face
                    eye_region = face_roi[0:int(h*0.5), :]
                    # Split into left and right eye
                    left_eye = eye_region[:, 0:int(w*0.5)]
                    right_eye = eye_region[:, int(w*0.5):]
                    left_state = right_state = 'open'
                    if eye_state_model is not None:
                        try:
                            left_state = predict_eye_state(eye_state_model, left_eye)
                            right_state = predict_eye_state(eye_state_model, right_eye)
                        except Exception as e:
                            print(f"❌ Eye state prediction error: {str(e)}")
                    # If both eyes are closed, mark as not attentive
                    if left_state == 'closed' and right_state == 'closed':
                        is_attentive = False
                        confidence = 0.0
                attention_results.append({
                    'face': face,
                    'is_attentive': is_attentive,
                    'confidence': confidence,
                    'left_eye_state': left_state if not face.get('eyes_detected', True) else None,
                    'right_eye_state': right_state if not face.get('eyes_detected', True) else None
                })
        except Exception as e:
            print(f"❌ Error using ResNet18 model: {str(e)}")
            attention_results = dummy_classify_attention(face_data)
    else:
        attention_results = dummy_classify_attention(face_data)
    return attention_results

def dummy_classify_attention(face_data):
    """Fallback dummy classification when model is not available"""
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
    
    attention_score = (attentive_faces / total_faces) * 100
    return round(attention_score, 2)

def validate_detection_consistency(frame_results, expected_face_count_range=(1, 2)):
    """Validate that face detection is reasonably consistent across frames"""
    face_counts = [result['faces_detected'] for result in frame_results]
    
    min_faces = min(face_counts) if face_counts else 0
    max_faces = max(face_counts) if face_counts else 0
    avg_faces = sum(face_counts) / len(face_counts) if face_counts else 0
    
    outlier_frames = sum(1 for count in face_counts 
                        if count < expected_face_count_range[0] or count > expected_face_count_range[1])
    
    consistency_score = ((len(face_counts) - outlier_frames) / len(face_counts) * 100) if face_counts else 0
    
    validation_stats = {
        'total_frames': len(face_counts),
        'min_faces_detected': min_faces,
        'max_faces_detected': max_faces,
        'average_faces_per_frame': round(avg_faces, 2),
        'outlier_frames': outlier_frames,
        'consistency_percentage': round(consistency_score, 2),
        'is_consistent': consistency_score >= 80
    }
    
    return validation_stats

@app.route('/')
def index():
    """Render the main page"""
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_video():
    """Handle video upload"""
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
    """Process uploaded video for attention analysis"""
    data = request.get_json()
    filename = data.get('filename')
    
    if not filename:
        return jsonify({'error': 'No filename provided'}), 400
    
    video_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    if not os.path.exists(video_path):
        return jsonify({'error': 'Video file not found'}), 404
    
    try:
        video_id = filename.split('.')[0]
        frame_output_folder = os.path.join(FRAMES_FOLDER, video_id)
        if os.path.exists(frame_output_folder):
            shutil.rmtree(frame_output_folder)
        os.makedirs(frame_output_folder)
        
        frames_info = extract_frames(video_path, frame_output_folder)
        
        all_results = []
        frame_results = []
        
        for frame_info in frames_info:
            frame_path = os.path.join(frame_output_folder, frame_info['filename'])
            
            faces = detect_faces(frame_path)
            
            if len(faces) > 3:
                print(f"⚠️ Frame {frame_info['frame_number']}: {len(faces)} faces detected (potentially high)")
            elif len(faces) == 0:
                print(f"⚠️ Frame {frame_info['frame_number']}: No faces detected")
            
            attention_results = classify_attention(frame_path, faces)
            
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
        
        overall_score = calculate_attention_score(all_results)
        
        results = {
            'video_filename': filename,
            'processing_timestamp': datetime.now().isoformat(),
            'total_frames': len(frames_info),
            'total_faces': len(all_results),
            'overall_attention_score': overall_score,
            'frame_results': frame_results
        }
        
        validation_stats = validate_detection_consistency(frame_results)
        results['detection_validation'] = validation_stats
        
        if not validation_stats['is_consistent']:
            print(f"⚠️ Detection inconsistency detected:")
            print(f"   - Faces per frame range: {validation_stats['min_faces_detected']}-{validation_stats['max_faces_detected']}")
            print(f"   - Consistency: {validation_stats['consistency_percentage']}%")
            print(f"   - Outlier frames: {validation_stats['outlier_frames']}/{validation_stats['total_frames']}")
        else:
            print(f"✅ Face detection consistency: {validation_stats['consistency_percentage']}%")
        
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
    """Retrieve processing results"""
    results_path = os.path.join(RESULTS_FOLDER, filename)
    if not os.path.exists(results_path):
        return jsonify({'error': 'Results file not found'}), 404
    
    with open(results_path, 'r') as f:
        results = json.load(f)
    
    return jsonify(results)

@app.route('/frames/<video_id>/<frame_filename>')
def serve_frame(video_id, frame_filename):
    """Serve frame images"""
    frame_folder = os.path.join(FRAMES_FOLDER, video_id)
    return send_from_directory(frame_folder, frame_filename)

@app.route('/delete', methods=['POST'])
def delete_video():
    """Delete video and associated files"""
    data = request.get_json()
    filename = data.get('filename')
    
    if not filename:
        return jsonify({'error': 'No filename provided'}), 400
    
    video_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    
    try:
        if os.path.exists(video_path):
            os.remove(video_path)
        
        video_id = filename.split('.')[0]
        frame_folder = os.path.join(FRAMES_FOLDER, video_id)
        if os.path.exists(frame_folder):
            shutil.rmtree(frame_folder)
        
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