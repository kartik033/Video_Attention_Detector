import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision.models import resnet18
import cv2
import numpy as np
from PIL import Image
import os

class AttentionClassifier:
    def __init__(self, model_path, device=None):
        """
        Initialize the attention classifier with ResNet18 model
        
        Args:
            model_path (str): Path to the saved model file
            device (str): Device to run the model on ('cpu' or 'cuda')
        """
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.transform = None
        self.model_path = model_path
        self.load_model()
        self.setup_transforms()
        
    def load_model(self):
        """Load the pre-trained ResNet18 model"""
        try:
            # Create ResNet18 architecture
            self.model = resnet18(pretrained=False)
            
            # Load the trained weights first to determine architecture
            checkpoint = torch.load(self.model_path, map_location=self.device)
            
            # Check if the model uses single output (sigmoid) or dual output (softmax)
            if isinstance(checkpoint, dict) and 'fc.0.weight' in checkpoint:
                # Model uses a sequential final layer with single output
                fc_weight = checkpoint['fc.0.weight']
                if fc_weight.shape[0] == 1:
                    # Single output for binary classification with sigmoid
                    self.model.fc = nn.Sequential(
                        nn.Linear(self.model.fc.in_features, 1),
                        nn.Sigmoid()
                    )
                    self.binary_output = True
                else:
                    # Multiple outputs for classification with softmax
                    self.model.fc = nn.Linear(self.model.fc.in_features, fc_weight.shape[0])
                    self.binary_output = False
            else:
                # Default: assume 2-class output with softmax
                self.model.fc = nn.Linear(self.model.fc.in_features, 2)
                self.binary_output = False
            
            # Handle different checkpoint formats
            if isinstance(checkpoint, dict):
                if 'model_state_dict' in checkpoint:
                    self.model.load_state_dict(checkpoint['model_state_dict'])
                elif 'state_dict' in checkpoint:
                    self.model.load_state_dict(checkpoint['state_dict'])
                else:
                    self.model.load_state_dict(checkpoint)
            else:
                self.model.load_state_dict(checkpoint)
            
            # Move model to device and set to evaluation mode
            self.model.to(self.device)
            self.model.eval()
            
            print(f"✅ Model loaded successfully on {self.device}")
            print(f"📊 Model output type: {'Single output (sigmoid)' if self.binary_output else 'Multi-class (softmax)'}")
            
        except Exception as e:
            print(f"❌ Error loading model: {str(e)}")
            raise
    
    def setup_transforms(self):
        """Setup image preprocessing transforms"""
        # Create transforms without ToTensor() to avoid numpy compatibility issue
        self.resize_transform = transforms.Resize((224, 224))
        self.normalize_transform = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],  # ImageNet standard normalization
            std=[0.229, 0.224, 0.225]
        )
    
    def preprocess_face_region(self, image, face_coords):
        """
        Extract and preprocess face region for model input
        
        Args:
            image (numpy.ndarray): Full frame image
            face_coords (dict): Face coordinates with keys 'x', 'y', 'width', 'height'
            
        Returns:
            torch.Tensor: Preprocessed face image tensor
        """
        try:
            # Extract face region
            x, y, w, h = face_coords['x'], face_coords['y'], face_coords['width'], face_coords['height']
            
            # Add some padding around the face
            padding = 0.2  # 20% padding
            pad_x = int(w * padding)
            pad_y = int(h * padding)
            
            # Calculate padded coordinates
            x1 = max(0, x - pad_x)
            y1 = max(0, y - pad_y)
            x2 = min(image.shape[1], x + w + pad_x)
            y2 = min(image.shape[0], y + h + pad_y)
            
            # Extract face region
            face_region = image[y1:y2, x1:x2]
            
            # Convert BGR to RGB (OpenCV uses BGR, PIL uses RGB)
            if len(face_region.shape) == 3 and face_region.shape[2] == 3:
                face_region_rgb = cv2.cvtColor(face_region, cv2.COLOR_BGR2RGB)
            else:
                face_region_rgb = face_region
            
            # Ensure the array is in the correct format for PIL
            face_region_rgb = np.asarray(face_region_rgb, dtype=np.uint8)
            
            # Handle different image modes with robust PIL conversion
            try:
                # Try multiple approaches for PIL Image.fromarray compatibility
                face_pil = None
                
                # Convert to standard numpy array format first
                face_array = np.array(face_region_rgb, dtype=np.uint8, copy=True)
                
                if len(face_array.shape) == 2:
                    # Grayscale image
                    face_pil = Image.fromarray(face_array, mode='L')
                elif len(face_array.shape) == 3 and face_array.shape[2] == 3:
                    # RGB image - try different approaches
                    try:
                        face_pil = Image.fromarray(face_array, mode='RGB')
                    except Exception as e1:
                        # Fallback: ensure array is contiguous and try again
                        try:
                            face_array_contiguous = np.ascontiguousarray(face_array)
                            face_pil = Image.fromarray(face_array_contiguous, mode='RGB')
                        except Exception as e2:
                            # Final fallback: create PIL image manually
                            try:
                                face_pil = Image.new('RGB', (face_array.shape[1], face_array.shape[0]))
                                face_pil.putdata([tuple(face_array[i, j]) for i in range(face_array.shape[0]) for j in range(face_array.shape[1])])
                            except Exception as e3:
                                raise ValueError(f"All PIL conversion methods failed: {e1}, {e2}, {e3}")
                else:
                    raise ValueError(f"Unsupported image shape: {face_array.shape}")
                
                if face_pil is None:
                    raise ValueError("Failed to create PIL Image")
                    
            except Exception as pil_error:
                print(f"❌ PIL Image conversion error: {str(pil_error)}")
                return None
            
            # Apply transforms manually to avoid torchvision numpy compatibility issue
            
            # 1. Resize
            face_resized = self.resize_transform(face_pil)
            
            # 2. Convert to tensor manually
            # Convert PIL to numpy array
            face_np = np.array(face_resized, dtype=np.float32) / 255.0  # Normalize to [0, 1]
            
            # Convert from HWC to CHW format for PyTorch
            if len(face_np.shape) == 3:  # RGB image
                face_np = face_np.transpose(2, 0, 1)  # HWC to CHW
            
            # Convert to torch tensor with compatibility fix
            try:
                face_tensor = torch.from_numpy(face_np).float()
            except TypeError:
                # Fallback for numpy/torch compatibility issues
                face_tensor = torch.tensor(face_np, dtype=torch.float32)
            
            # 3. Apply normalization
            face_tensor = self.normalize_transform(face_tensor)
            
            return face_tensor.unsqueeze(0)  # Add batch dimension
            
        except Exception as e:
            print(f"❌ Error preprocessing face region: {str(e)}")
            print(f"   Error type: {type(e)}")
            import traceback
            traceback.print_exc()
            return None
    
    def predict_attention(self, image_path, face_coords):
        """
        Predict attention level for a face in an image
        
        Args:
            image_path (str): Path to the image file
            face_coords (dict): Face coordinates
            
        Returns:
            tuple: (is_attentive, confidence_score)
        """
        try:
            # Load image
            image = cv2.imread(image_path)
            if image is None:
                raise ValueError(f"Could not load image: {image_path}")
            
            # Preprocess face region
            face_tensor = self.preprocess_face_region(image, face_coords)
            if face_tensor is None:
                return False, 0.0
            
            # Move to device
            face_tensor = face_tensor.to(self.device)
            
            # Make prediction
            with torch.no_grad():
                outputs = self.model(face_tensor)
                
                if self.binary_output:
                    # Single output with sigmoid activation (already applied in model)
                    confidence = outputs[0][0].item()  # Sigmoid output between 0 and 1
                    is_attentive = confidence > 0.5
                else:
                    # Multi-class output with softmax
                    probabilities = torch.softmax(outputs, dim=1)
                    _, predicted = torch.max(outputs, 1)
                    confidence = probabilities[0][predicted.item()].item()
                    is_attentive = predicted.item() == 1
                
            return is_attentive, confidence
            
        except Exception as e:
            print(f"❌ Error predicting attention: {str(e)}")
            return False, 0.0
    
    def batch_predict(self, image_path, faces_list):
        """
        Predict attention for multiple faces in a single image
        
        Args:
            image_path (str): Path to the image file
            faces_list (list): List of face coordinate dictionaries
            
        Returns:
            list: List of (is_attentive, confidence) tuples
        """
        try:
            # Load image once
            image = cv2.imread(image_path)
            if image is None:
                raise ValueError(f"Could not load image: {image_path}")
            
            results = []
            face_tensors = []
            valid_indices = []
            
            # Preprocess all faces
            for i, face_coords in enumerate(faces_list):
                face_tensor = self.preprocess_face_region(image, face_coords)
                if face_tensor is not None:
                    face_tensors.append(face_tensor)
                    valid_indices.append(i)
                else:
                    results.append((False, 0.0))
            
            if face_tensors:
                # Batch process valid faces
                batch_tensor = torch.cat(face_tensors, dim=0).to(self.device)
                
                with torch.no_grad():
                    outputs = self.model(batch_tensor)
                    
                    # Process results
                    batch_results = []
                    
                    if self.binary_output:
                        # Single output with sigmoid
                        for i in range(len(face_tensors)):
                            confidence = outputs[i][0].item()  # Sigmoid output between 0 and 1
                            is_attentive = confidence > 0.5
                            batch_results.append((is_attentive, confidence))
                    else:
                        # Multi-class output with softmax
                        probabilities = torch.softmax(outputs, dim=1)
                        _, predicted = torch.max(outputs, 1)
                        
                        for i in range(len(face_tensors)):
                            is_attentive = predicted[i].item() == 1
                            confidence = probabilities[i][predicted[i].item()].item()
                            batch_results.append((is_attentive, confidence))
                    
                    # Insert batch results into final results at correct positions
                    valid_idx = 0
                    final_results = []
                    for i in range(len(faces_list)):
                        if i in valid_indices:
                            final_results.append(batch_results[valid_idx])
                            valid_idx += 1
                        else:
                            final_results.append((False, 0.0))
                    
                    return final_results
            
            return [(False, 0.0) for _ in faces_list]
            
        except Exception as e:
            print(f"❌ Error in batch prediction: {str(e)}")
            return [(False, 0.0) for _ in faces_list]

def get_model_info():
    """Get information about the loaded model"""
    return {
        "model_type": "ResNet18",
        "task": "Attention Classification",
        "input_size": "224x224",
        "classes": ["Not Attentive", "Attentive"],
        "framework": "PyTorch"
    }
