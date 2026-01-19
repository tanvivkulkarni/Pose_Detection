import streamlit as st
import mediapipe as mp
import cv2
import numpy as np
import tempfile
from PIL import Image
import torch
import torch.nn as nn
from typing import Tuple, Dict, List, Optional
import time

# Initialize MediaPipe
mp_drawing = mp.solutions.drawing_utils
mp_holistic = mp.solutions.holistic

# Cache MediaPipe Holistic model for faster startup
@st.cache_resource
def get_holistic_model(confidence: float = 0.5):
    """Get cached MediaPipe Holistic model for faster initialization"""
    return mp_holistic.Holistic(
        min_detection_confidence=confidence,
        min_tracking_confidence=confidence,
        model_complexity=1,  # Use lighter model for better performance
        static_image_mode=False,  # Video mode for faster processing
        smooth_landmarks=True
    )

# Pre-initialize MediaPipe model at startup for instant access
if 'holistic_model' not in st.session_state:
    st.session_state['holistic_model'] = get_holistic_model(0.5)

# ==================== PyTorch Model Inference ====================

class PoseModel(nn.Module):
    """Placeholder PyTorch model for pose estimation"""
    def __init__(self, input_shape=(3, 256, 256), num_keypoints=33):
        super(PoseModel, self).__init__()
        self.input_shape = input_shape
        self.num_keypoints = num_keypoints
        # Simple CNN backbone
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.fc = nn.Linear(256, num_keypoints * 3)  # x, y, confidence for each keypoint
    
    def forward(self, x):
        x = self.backbone(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x.view(-1, self.num_keypoints, 3)

@st.cache_resource
def load_pytorch_model(model_path: Optional[str] = None, device: str = 'cpu'):
    """
    Load PyTorch model for pose estimation
    
    Args:
        model_path: Path to .pth or .pt model file. If None, creates a placeholder model.
        device: Device to load model on ('cpu' or 'cuda')
    
    Returns:
        model: Loaded PyTorch model
        model_info: Dictionary with model metadata (input_shape, num_keypoints, etc.)
    """
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    
    if model_path and model_path != "":
        try:
            # Try to load user's model
            checkpoint = torch.load(model_path, map_location=device)
            
            # Try to infer model structure from checkpoint
            if isinstance(checkpoint, dict):
                if 'model' in checkpoint:
                    model = checkpoint['model']
                elif 'state_dict' in checkpoint:
                    # Need model architecture - create placeholder
                    model = PoseModel()
                    model.load_state_dict(checkpoint['state_dict'])
                else:
                    model = PoseModel()
                    model.load_state_dict(checkpoint)
            else:
                model = checkpoint
            
            model = model.to(device)
            model.eval()
            
            # Extract model info
            if hasattr(model, 'input_shape'):
                input_shape = model.input_shape
            else:
                input_shape = (3, 256, 256)  # Default
            
            if hasattr(model, 'num_keypoints'):
                num_keypoints = model.num_keypoints
            else:
                num_keypoints = 33  # Default MediaPipe pose keypoints
            
            model_info = {
                'input_shape': input_shape,
                'num_keypoints': num_keypoints,
                'device': device,
                'loaded': True
            }
            
            return model, model_info
            
        except Exception as e:
            st.warning(f"Could not load model from {model_path}: {str(e)}. Using placeholder model.")
    
    # Create placeholder model (automatic initialization)
    model = PoseModel(input_shape=(3, 256, 256), num_keypoints=33)
    model = model.to(device)
    model.eval()
    
    model_info = {
        'input_shape': (3, 256, 256),
        'num_keypoints': 33,
        'device': device,
        'loaded': False
    }
    
    return model, model_info

def match_input_shape(image: np.ndarray, target_shape: Tuple[int, int, int]) -> Tuple[np.ndarray, Dict]:
    """
    Preprocess image to match model input shape
    
    Args:
        image: Input image (H, W, C) in RGB format
        target_shape: Target shape (C, H, W)
    
    Returns:
        processed_image: Preprocessed image tensor
        transform_info: Dictionary with transformation details
    """
    h, w, c = image.shape
    target_c, target_h, target_w = target_shape
    
    # Resize image
    resized = cv2.resize(image, (target_w, target_h))
    
    # Normalize to [0, 1]
    normalized = resized.astype(np.float32) / 255.0
    
    # Convert to tensor and change to (C, H, W)
    tensor = torch.from_numpy(normalized).permute(2, 0, 1)
    
    # Add batch dimension
    tensor = tensor.unsqueeze(0)
    
    transform_info = {
        'original_shape': (h, w, c),
        'target_shape': target_shape,
        'scale_x': target_w / w,
        'scale_y': target_h / h
    }
    
    return tensor, transform_info

def validate_output(predictions: torch.Tensor, num_keypoints: int, confidence_threshold: float = 0.5) -> Dict:
    """
    Validate model output: check labels and confidence scores
    
    Args:
        predictions: Model output tensor (B, num_keypoints, 3) where 3 = [x, y, confidence]
        num_keypoints: Expected number of keypoints
        confidence_threshold: Minimum confidence threshold
    
    Returns:
        validation_result: Dictionary with validation results
    """
    predictions = predictions.detach().cpu().numpy()
    
    if len(predictions.shape) == 3:
        predictions = predictions[0]  # Remove batch dimension
    
    # Check shape
    if predictions.shape[0] != num_keypoints:
        return {
            'valid': False,
            'error': f'Expected {num_keypoints} keypoints, got {predictions.shape[0]}',
            'detected_keypoints': 0,
            'high_confidence_keypoints': 0,
            'avg_confidence': 0.0
        }
    
    # Extract coordinates and confidence
    if predictions.shape[1] >= 3:
        coords = predictions[:, :2]  # x, y
        confidences = predictions[:, 2]  # confidence
    else:
        coords = predictions[:, :2]
        confidences = np.ones(predictions.shape[0]) * 0.5  # Default confidence
    
    # Validate confidence scores
    valid_confidences = np.all((confidences >= 0.0) & (confidences <= 1.0))
    if not np.all(valid_confidences):
        confidences = np.clip(confidences, 0.0, 1.0)
    
    # Count high confidence keypoints
    high_confidence_mask = confidences >= confidence_threshold
    high_confidence_count = np.sum(high_confidence_mask)
    
    # Calculate average confidence
    avg_confidence = np.mean(confidences)
    
    validation_result = {
        'valid': True,
        'detected_keypoints': num_keypoints,
        'high_confidence_keypoints': int(high_confidence_count),
        'avg_confidence': float(avg_confidence),
        'confidences': confidences.tolist(),
        'coordinates': coords.tolist(),
        'labels': [f'keypoint_{i}' for i in range(num_keypoints)]
    }
    
    return validation_result

def run_model_inference(model, model_info: Dict, image: np.ndarray) -> Dict:
    """
    Run complete inference pipeline: preprocess -> inference -> validate
    
    Args:
        model: PyTorch model
        model_info: Model metadata dictionary
        image: Input image (H, W, C) in RGB format
    
    Returns:
        result: Dictionary with predictions and validation results
    """
    device = model_info['device']
    input_shape = model_info['input_shape']
    
    # Preprocess image
    input_tensor, transform_info = match_input_shape(image, input_shape)
    input_tensor = input_tensor.to(device)
    
    # Run inference
    with torch.no_grad():
        try:
            predictions = model(input_tensor)
        except Exception as e:
            return {
                'success': False,
                'error': f'Inference failed: {str(e)}',
                'predictions': None,
                'validation': None
            }
    
    # Validate output
    validation = validate_output(
        predictions, 
        model_info['num_keypoints'],
        confidence_threshold=st.session_state.get('confidence', 0.5)
    )
    
    return {
        'success': True,
        'predictions': predictions.cpu().numpy(),
        'validation': validation,
        'transform_info': transform_info
    }

def recognize_gesture(results) -> Tuple[str, float]:
    """
    Recognize gestures from MediaPipe results with improved accuracy
    Uses motion detection to distinguish static raised hand from waving
    
    Returns:
        gesture_label: String label of detected gesture
        confidence: Confidence score (0-1)
    """
    gesture_label = "NO GESTURE"
    confidence = 0.0
    
    # Check for hand landmarks
    left_hand = results.left_hand_landmarks
    right_hand = results.right_hand_landmarks
    pose = results.pose_landmarks
    
    # Helper function to detect hand motion
    def detect_hand_motion(hand_landmarks, hand_side):
        """Detect if hand is moving (waving) or static"""
        if not hand_landmarks:
            return False
        
        wrist = hand_landmarks.landmark[0]
        current_pos = (wrist.x, wrist.y)
        
        # Get motion history for this hand
        history = st.session_state['hand_motion_history'][hand_side]
        
        # Add current position to history (keep last 5 positions)
        history.append(current_pos)
        if len(history) > 5:
            history.pop(0)
        
        # Need at least 3 positions to detect motion
        if len(history) < 3:
            return False
        
        # Calculate total movement distance over recent frames
        total_movement = 0.0
        for i in range(1, len(history)):
            dx = history[i][0] - history[i-1][0]
            dy = history[i][1] - history[i-1][1]
            distance = (dx**2 + dy**2)**0.5
            total_movement += distance
        
        # Average movement per frame
        avg_movement = total_movement / (len(history) - 1)
        
        # Threshold for waving: significant movement (> 0.01 per frame)
        is_waving = avg_movement > 0.01
        
        return is_waving
    
    # Helper function to detect leg/ankle motion (for walking detection)
    def detect_leg_motion(ankle_landmark, leg_side):
        """Detect if leg/ankle is moving (walking) or static"""
        if ankle_landmark is None:
            return False
        
        current_pos = (ankle_landmark.x, ankle_landmark.y)
        
        # Get motion history for this leg
        history = st.session_state['foot_motion_history'][leg_side]
        
        # Add current position to history (keep last 8 positions for walking pattern)
        history.append(current_pos)
        if len(history) > 8:
            history.pop(0)
        
        # Need at least 4 positions to detect walking motion
        if len(history) < 4:
            return False
        
        # Calculate total movement distance over recent frames (X and Y)
        total_movement = 0.0
        for i in range(1, len(history)):
            dx = history[i][0] - history[i-1][0]
            dy = history[i][1] - history[i-1][1]
            distance = (dx**2 + dy**2)**0.5
            total_movement += distance
        
        # Average movement per frame
        avg_movement = total_movement / (len(history) - 1)
        
        # IMPROVED: Also check for position variance (helps detect walking towards/away from camera)
        # When walking towards camera, X/Y movement might be small but variance increases
        has_variance = False
        if len(history) >= 6:
            # Check if position alternates (walking pattern)
            x_positions = [pos[0] for pos in history[-6:]]
            y_positions = [pos[1] for pos in history[-6:]]
            
            # Calculate variance - walking creates more variance than standing
            x_variance = np.var(x_positions)
            y_variance = np.var(y_positions)
            
            # If there's significant variance, leg is moving
            position_variance = x_variance + y_variance
            has_variance = position_variance > 0.0005  # Threshold for movement
        
        # Threshold for walking: moderate movement (> 0.008 per frame) OR significant variance
        # Lower threshold slightly to catch subtle movements when walking towards camera
        is_moving = avg_movement > 0.006 or (len(history) >= 6 and has_variance)
        
        return is_moving
    
    if not pose:
        return gesture_label, confidence
    
    # Get pose landmarks
    landmarks = pose.landmark
    
    # Check visibility of key landmarks
    def is_visible(landmark_idx):
        return landmarks[landmark_idx].visibility > 0.5
    
    # Check for hand gestures first (higher priority)
    # Check for both hands raised
    if left_hand and right_hand:
        left_wrist = left_hand.landmark[0]
        right_wrist = right_hand.landmark[0]
        
        # Check if shoulders and face are visible
        if is_visible(11) and is_visible(12) and is_visible(0):  # Shoulders and nose
            left_shoulder_y = landmarks[11].y
            right_shoulder_y = landmarks[12].y
            nose_y = landmarks[0].y
            
            # IMPROVED: Multiple ways to detect if hands are raised
            # Method 1: Wrists above shoulders (more lenient threshold)
            left_raised_above_shoulder = left_wrist.y < left_shoulder_y - 0.05  # More lenient
            right_raised_above_shoulder = right_wrist.y < right_shoulder_y - 0.05  # More lenient
            
            # Method 2: Check if wrists are above elbows (alternative check)
            left_elbow_y = landmarks[13].y if is_visible(13) else left_shoulder_y
            right_elbow_y = landmarks[14].y if is_visible(14) else right_shoulder_y
            left_raised_above_elbow = left_wrist.y < left_elbow_y - 0.03
            right_raised_above_elbow = right_wrist.y < right_elbow_y - 0.03
            
            # Hand is raised if ANY of these conditions are true
            left_raised = left_raised_above_shoulder or left_raised_above_elbow
            right_raised = right_raised_above_shoulder or right_raised_above_elbow
            
            # IMPROVED: Check if hands are near face - consider both Y and X distance
            # When standing, hands might appear closer to face in Y but be extended in X
            left_y_distance = abs(left_wrist.y - nose_y)
            right_y_distance = abs(right_wrist.y - nose_y)
            left_x_distance = abs(left_wrist.x - landmarks[0].x) if is_visible(0) else 1.0
            right_x_distance = abs(right_wrist.x - landmarks[0].x) if is_visible(0) else 1.0
            
            # Only consider "near face" if hand is VERY close in BOTH dimensions (actually touching face)
            # Made more strict - only if really touching face
            left_near_face = (left_y_distance < 0.08) and (left_x_distance < 0.12)
            right_near_face = (right_y_distance < 0.08) and (right_x_distance < 0.12)
            
            # IMPROVED: Also check if hands are clearly extended outward from body
            # If hands are extended outward, they're definitely raised (even if close to face in Y)
            if is_visible(11) and is_visible(12):
                body_center_x = (landmarks[11].x + landmarks[12].x) / 2
                left_extended = left_wrist.x < body_center_x - 0.03  # More lenient threshold
                right_extended = right_wrist.x > body_center_x + 0.03  # More lenient threshold
                
                # If hands are extended outward OR clearly raised above elbow, override "near face" check
                if left_extended or left_raised_above_elbow:
                    left_near_face = False
                if right_extended or right_raised_above_elbow:
                    right_near_face = False
            
            # Only classify as "BOTH HANDS RAISED" if raised (in any way) AND not actually touching face
            if left_raised and right_raised and not (left_near_face or right_near_face):
                # Check for motion (waving) - primary indicator
                left_moving = detect_hand_motion(left_hand, 'left')
                right_moving = detect_hand_motion(right_hand, 'right')
                
                # If either hand is moving significantly, it's waving
                if left_moving or right_moving:
                    gesture_label = "BOTH HANDS WAVING"
                    confidence = 0.92
                else:
                    # Static raised hands
                    gesture_label = "BOTH HANDS RAISED"
                    confidence = 0.88
                return gesture_label, confidence
    
    # Check for single hand raised or waving
    if left_hand or right_hand:
        hand_landmarks = left_hand if left_hand else right_hand
        shoulder_idx = 11 if left_hand else 12
        is_left = left_hand is not None
        
        if is_visible(shoulder_idx):
            wrist = hand_landmarks.landmark[0]
            index_tip = hand_landmarks.landmark[8]
            index_mcp = hand_landmarks.landmark[5]  # Index finger MCP
            middle_tip = hand_landmarks.landmark[12]
            middle_mcp = hand_landmarks.landmark[9]  # Middle finger MCP
            ring_tip = hand_landmarks.landmark[16]
            ring_mcp = hand_landmarks.landmark[13]
            pinky_tip = hand_landmarks.landmark[20]
            pinky_mcp = hand_landmarks.landmark[17]  # Pinky MCP
            thumb_tip = hand_landmarks.landmark[4]
            thumb_ip = hand_landmarks.landmark[3]  # Thumb IP
            
            shoulder_y = landmarks[shoulder_idx].y
            nose_y = landmarks[0].y if is_visible(0) else shoulder_y - 0.15
            
            # IMPROVED: Multiple ways to detect if hand is raised
            # Method 1: Wrist above shoulder (more lenient threshold)
            hand_raised_above_shoulder = wrist.y < shoulder_y - 0.05  # More lenient: 0.05 instead of 0.08
            
            # Method 2: Check if wrist is above elbow (alternative check)
            elbow_idx = 13 if is_left else 14
            hand_raised_above_elbow = False
            if is_visible(elbow_idx):
                elbow_y = landmarks[elbow_idx].y
                hand_raised_above_elbow = wrist.y < elbow_y - 0.03  # Wrist clearly above elbow
            
            # Method 3: Check if finger tips are above shoulder (hand is clearly raised)
            finger_tips_above_shoulder = (
                index_tip.y < shoulder_y or 
                middle_tip.y < shoulder_y or 
                pinky_tip.y < shoulder_y
            )
            
            # Hand is raised if ANY of these conditions are true
            hand_raised = hand_raised_above_shoulder or hand_raised_above_elbow or finger_tips_above_shoulder
            
            # IMPROVED: Check if hand is near face - consider both Y and X distance
            # When standing, hands might appear closer to face in Y but be extended in X
            y_distance = abs(wrist.y - nose_y)
            x_distance = abs(wrist.x - landmarks[0].x) if is_visible(0) else 1.0
            # Only consider "near face" if hand is VERY close in BOTH dimensions (actually touching face)
            # Made more lenient: hand must be very close to face to be considered "touching"
            hand_near_face = (y_distance < 0.08) and (x_distance < 0.12)  # More strict - only if really touching
            
            # IMPROVED: Also check if hand is clearly extended outward from body
            # If hand is extended outward, it's definitely raised (even if close to face in Y)
            hand_extended_from_body = False
            if is_visible(11) and is_visible(12):
                body_center_x = (landmarks[11].x + landmarks[12].x) / 2
                if is_left:
                    hand_extended_from_body = wrist.x < body_center_x - 0.03  # More lenient threshold
                else:
                    hand_extended_from_body = wrist.x > body_center_x + 0.03  # More lenient threshold
            
            # If hand is extended outward OR clearly raised above elbow/fingers, override "near face" check
            if hand_extended_from_body or hand_raised_above_elbow or finger_tips_above_shoulder:
                hand_near_face = False  # Hand is clearly raised, not touching face
            
            # Process if hand is raised (in any way) AND not actually touching face
            if hand_raised and not hand_near_face:
                # ==========ILLEGAL HAND GESTURES (Dynamic - works with hand front or back) ===============
                # Raised middle Finger
                # index ring and pinky finger should be curled down
                
                # Method 1: Check if middle finger is extended (relative to MCP)
                middle_extended_mcp = middle_tip.y < middle_mcp.y - 0.01
                
                # Method 2: Check if middle finger is extended (relative to wrist) - works when hand is turned
                middle_extended_wrist = middle_tip.y < wrist.y - 0.02
                
                # Middle finger is extended if EITHER method works
                middle_extended = middle_extended_mcp or middle_extended_wrist
                
                # Method 1: Check if other fingers are curled (relative to MCP)
                index_curled_mcp = index_tip.y >= index_mcp.y - 0.01
                ring_curled_mcp = ring_tip.y >= ring_mcp.y - 0.01
                pinky_curled_mcp = pinky_tip.y >= pinky_mcp.y - 0.01
                
                # Method 2: Check if other fingers are curled (relative to wrist) - works when hand is turned
                index_curled_wrist = index_tip.y >= wrist.y - 0.01
                ring_curled_wrist = ring_tip.y >= wrist.y - 0.01
                pinky_curled_wrist = pinky_tip.y >= wrist.y - 0.01
                
                # Fingers are curled if EITHER method works
                index_curled = index_curled_mcp or index_curled_wrist
                ring_curled = ring_curled_mcp or ring_curled_wrist
                pinky_curled = pinky_curled_mcp or pinky_curled_wrist
                
                # IMPROVED: Check relative positions - middle should be clearly higher than others
                # This works regardless of hand orientation
                middle_higher_than_index = middle_tip.y < index_tip.y - 0.01  # Middle clearly higher
                middle_higher_than_ring = middle_tip.y < ring_tip.y - 0.01   # Middle clearly higher
                middle_higher_than_pinky = middle_tip.y < pinky_tip.y - 0.01 # Middle clearly higher
                
                # Alternative: Check if middle finger tip is the highest among all fingers
                all_finger_tips = [index_tip.y, middle_tip.y, ring_tip.y, pinky_tip.y]
                middle_is_highest = middle_tip.y == min(all_finger_tips)
                
                # Illegal gesture: middle extended AND others curled AND middle is highest
                is_illegal = (middle_extended and 
                            index_curled and ring_curled and pinky_curled and
                            ((middle_higher_than_index and middle_higher_than_ring and middle_higher_than_pinky) or
                             middle_is_highest))

                if is_illegal:
                    gesture_label = "ILLEGAL HAND GESTURE, Please make appropriate gestures"
                    # Higher confidence if hand is extended outward
                    if is_visible(11) and is_visible(12):
                        body_center_x = (landmarks[11].x + landmarks[12].x) / 2
                        if is_left:
                            hand_extended = wrist.x < body_center_x - 0.02
                        else:
                            hand_extended = wrist.x > body_center_x + 0.02
                        
                        if hand_extended:
                            confidence = 0.92
                        else:
                            confidence = 0.88
                    else:
                        confidence = 0.88
                    return gesture_label, confidence
                
                # ========== VICTORY GESTURE DETECTION (Priority: Check first) ==========
                # Victory gesture: Index and middle fingers extended in "V" shape
                # Ring and pinky fingers should be curled down
                
                # Check if index and middle fingers are extended upward
                index_extended = index_tip.y < index_mcp.y - 0.01  # Index tip above MCP
                middle_extended = middle_tip.y < middle_mcp.y - 0.01  # Middle tip above MCP
                
                # Check if ring and pinky fingers are curled down (not extended)
                # Get ring finger MCP (landmark index 13 for ring MCP)
                ring_mcp = hand_landmarks.landmark[13]  # Ring finger MCP
                ring_curled = ring_tip.y >= ring_mcp.y - 0.02  # Ring tip at or below ring MCP
                pinky_curled = pinky_tip.y >= pinky_mcp.y - 0.02  # Pinky tip at or below pinky MCP
                
                # Check if index and middle form a "V" shape (spread apart)
                index_middle_spread = abs(index_tip.x - middle_tip.x)
                v_shape = index_middle_spread > 0.02  # Fingers spread apart (V shape)
                
                # Victory gesture detected if:
                # - Index and middle fingers extended
                # - Ring and pinky fingers curled
                # - Index and middle form V shape
                is_victory = (index_extended and middle_extended and 
                             ring_curled and pinky_curled and 
                             v_shape)
                
                if is_victory:
                    gesture_label = "VICTORY"
                    # Higher confidence if hand is extended outward
                    if is_visible(11) and is_visible(12):
                        body_center_x = (landmarks[11].x + landmarks[12].x) / 2
                        if is_left:
                            hand_extended = wrist.x < body_center_x - 0.02
                        else:
                            hand_extended = wrist.x > body_center_x + 0.02
                        
                        if hand_extended:
                            confidence = 0.92
                        else:
                            confidence = 0.88
                    else:
                        confidence = 0.88
                    
                    return gesture_label, confidence


                
                # ========== WAVING/RAISED HAND DETECTION ==========
                # Improved finger spread detection - check multiple finger pairs
                # Check spread between index and pinky (main indicator)
                index_pinky_spread = abs(index_tip.x - pinky_tip.x)
                # Check spread between index and middle
                index_middle_spread = abs(index_tip.x - middle_tip.x)
                # Check spread between middle and ring
                middle_ring_spread = abs(middle_tip.x - ring_tip.x)
                
                # Waving: fingers should be spread (open hand)
                # Use average of spreads for more robust detection
                avg_spread = (index_pinky_spread + index_middle_spread + middle_ring_spread) / 3
                finger_spread = avg_spread > 0.03 or index_pinky_spread > 0.04  # More lenient
                
                # Check if fingers are extended upward (not curled down)
                # Compare tips to MCP joints (more reliable than wrist)
                fingers_extended_up = (
                    index_tip.y < index_mcp.y - 0.01 and  # Index extended
                    middle_tip.y < middle_mcp.y - 0.01 and  # Middle extended
                    pinky_tip.y < pinky_mcp.y - 0.01  # Pinky extended
                )
                
                # Alternative check: tips should be above wrist
                fingers_above_wrist = (
                    index_tip.y < wrist.y and 
                    middle_tip.y < wrist.y and 
                    pinky_tip.y < wrist.y
                )
                
                # Use either check (more lenient)
                fingers_extended = fingers_extended_up or fingers_above_wrist
                
                # Check if hand is extended outward from body
                # Get body center (average of shoulders)
                if is_visible(11) and is_visible(12):
                    body_center_x = (landmarks[11].x + landmarks[12].x) / 2
                else:
                    body_center_x = landmarks[shoulder_idx].x
                
                # For left hand: wrist should be to the left of body center
                # For right hand: wrist should be to the right of body center
                # More lenient threshold
                if is_left:
                    hand_extended = wrist.x < body_center_x - 0.02  # Reduced from 0.03
                else:
                    hand_extended = wrist.x > body_center_x + 0.02  # Reduced from 0.03
                
                # Calculate height difference for confidence
                height_diff = shoulder_y - wrist.y
                
                # Detect hand motion (waving) - PRIMARY indicator
                hand_side = 'left' if is_left else 'right'
                is_moving = detect_hand_motion(hand_landmarks, hand_side)
                
                # WAVING HAND: hand is moving (waving motion detected)
                if is_moving:
                    gesture_label = "WAVING HAND"
                    # Higher confidence if also extended outward and fingers spread
                    if hand_extended and finger_spread:
                        confidence = min(0.95, 0.85 + height_diff * 1.2)
                    elif finger_spread:
                        confidence = min(0.92, 0.80 + height_diff * 1.0)
                    else:
                        confidence = min(0.88, 0.75 + height_diff * 0.9)
                # RAISED HAND: hand is static (not moving) but raised
                elif hand_raised:
                    gesture_label = "RAISED HAND"
                    # Higher confidence if extended outward
                    if hand_extended:
                        confidence = min(0.90, 0.72 + height_diff * 1.0)
                    else:
                        confidence = min(0.85, 0.68 + height_diff * 0.9)
                
                if gesture_label != "NO GESTURE":
                    return gesture_label, confidence
    
    # Check for sitting vs standing pose (only if no hand gesture detected)
    # Check visibility of lower body landmarks - need at least hips and knees visible
    # Initialize pose variables
    is_sitting = False
    is_standing = False
    
    if (is_visible(23) and is_visible(24)):  # At least hips visible
        
        left_hip = landmarks[23]
        right_hip = landmarks[24]
        
        # Calculate average hip position
        avg_hip_y = (left_hip.y + right_hip.y) / 2
        
        # Check if knees are visible
        knees_visible = is_visible(25) and is_visible(26)
        ankles_visible = is_visible(27) and is_visible(28)
        
        if knees_visible:
            left_knee = landmarks[25]
            right_knee = landmarks[26]
            avg_knee_y = (left_knee.y + right_knee.y) / 2
            
            # Calculate vertical distance (in normalized coordinates)
            # In MediaPipe: y increases downward, so smaller y = higher up
            hip_to_knee_dist = avg_knee_y - avg_hip_y  # Positive when knee is below hip
            
            if ankles_visible:
                left_ankle = landmarks[27]
                right_ankle = landmarks[28]
                avg_ankle_y = (left_ankle.y + right_ankle.y) / 2
                
                knee_to_ankle_dist = avg_ankle_y - avg_knee_y
                hip_to_ankle_dist = avg_ankle_y - avg_hip_y
            else:
                # If ankles not visible, estimate based on knees
                knee_to_ankle_dist = 0.15  # Default estimate
                hip_to_ankle_dist = hip_to_knee_dist + knee_to_ankle_dist
            
            # Determine pose with improved logic
            # (is_sitting and is_standing already initialized above)
            
            # Standing: Hips are clearly above knees, and legs are extended
            # Threshold: hip_to_knee_dist should be > 0.10 (hips at least 0.10 above knees)
            if hip_to_knee_dist > 0.10:
                # Check leg extension if ankles visible
                if ankles_visible:
                    # Standing requires: hips above knees AND knees above ankles AND good extension
                    if (knee_to_ankle_dist > 0.12 and hip_to_ankle_dist > 0.28):
                        is_standing = True
                        confidence = min(0.88, 0.72 + (hip_to_ankle_dist - 0.28) * 0.4)
                    else:
                        # Legs not fully extended - might be sitting or transitioning
                        is_sitting = True
                        confidence = min(0.85, 0.70 + (0.10 - abs(hip_to_knee_dist - 0.10)) * 1.0)
                else:
                    # Ankles not visible, but hips clearly above knees suggests standing
                    if hip_to_knee_dist > 0.15:  # Very clear separation
                        is_standing = True
                        confidence = min(0.80, 0.65 + (hip_to_knee_dist - 0.15) * 0.5)
                    else:
                        is_sitting = True
                        confidence = 0.70
            
            # Sitting: Knees are at similar level to or above hips
            # Threshold: hip_to_knee_dist should be <= 0.10 (knees close to or above hips)
            elif hip_to_knee_dist <= 0.10:
                is_sitting = True
                # Higher confidence if knees are actually above hips (negative or very small distance)
                if hip_to_knee_dist <= 0.05:
                    confidence = min(0.92, 0.80 + (0.05 - hip_to_knee_dist) * 2.0)
                else:
                    confidence = min(0.85, 0.75 + (0.10 - hip_to_knee_dist) * 1.0)
            
            # Edge case: very close distances
            else:
                # If distance is very small but positive, likely sitting with slightly bent legs
                is_sitting = True
                confidence = 0.75
        
        else:
            # Only hips visible, can't determine pose accurately
            # But if we have upper body, we can make an educated guess
            if is_visible(11) and is_visible(12):  # Shoulders visible
                shoulder_y = (landmarks[11].y + landmarks[12].y) / 2
                # If hips are relatively low compared to shoulders, might be sitting
                if avg_hip_y > shoulder_y + 0.25:  # Hips much lower than shoulders
                    is_sitting = True
                    confidence = 0.65
                else:
                    is_standing = True
                    confidence = 0.60
        
        if is_sitting:
            gesture_label = "SITTING POSE"
        elif is_standing:
            # Check for walking: standing + leg movement
            if ankles_visible:
                left_ankle = landmarks[27]
                right_ankle = landmarks[28]
                
                # Detect motion in both legs
                left_leg_moving = detect_leg_motion(left_ankle, 'left')
                right_leg_moving = detect_leg_motion(right_ankle, 'right')
                
                # Walking detected if at least one leg is moving significantly
                # Or if both legs are moving (alternating pattern)
                if left_leg_moving or right_leg_moving:
                    gesture_label = "WALKING"
                    # Higher confidence if both legs are moving (clear walking pattern)
                    if left_leg_moving and right_leg_moving:
                        confidence = min(0.92, confidence + 0.15)
                    else:
                        confidence = min(0.88, confidence + 0.10)
                else:
                    gesture_label = "STANDING POSE"
            else:
                gesture_label = "STANDING POSE"
        else:
            # IMPROVED: Check for walking even if standing detection is uncertain
            # This helps detect walking towards/away from camera
            if ankles_visible:
                left_ankle = landmarks[27]
                right_ankle = landmarks[28]
                
                # Detect motion in both legs
                left_leg_moving = detect_leg_motion(left_ankle, 'left')
                right_leg_moving = detect_leg_motion(right_ankle, 'right')
                
                # If legs are moving, it's likely walking (even if pose detection is uncertain)
                if left_leg_moving or right_leg_moving:
                    gesture_label = "WALKING"
                    # Lower confidence since pose detection was uncertain
                    if left_leg_moving and right_leg_moving:
                        confidence = 0.80  # Both legs moving = clear walking
                    else:
                        confidence = 0.75  # One leg moving = possible walking
    
    return gesture_label, confidence

# ==================== Keypoint Extraction and Configuration ====================

# Configuration for used landmarks (key points for pose estimation)
USED_LANDMARKS = [
    0,   # Nose
    2,   # Left eye inner
    5,   # Right eye inner
    7,   # Left ear
    8,   # Right ear
    11,  # Left shoulder
    12,  # Right shoulder
    13,  # Left elbow
    14,  # Right elbow
    15,  # Left wrist
    16,  # Right wrist
    23,  # Left hip
    24,  # Right hip
    25,  # Left knee
    26,  # Right knee
    27,  # Left ankle
    28,  # Right ankle
]

def draw_used_landmarks(image: np.ndarray, pose_landmarks, 
                        used_landmark_indices: List[int] = None) -> np.ndarray:
    """
    Draw only used landmarks with black lines and red dots
    
    Args:
        image: Image to draw on
        pose_landmarks: MediaPipe pose landmarks
        used_landmark_indices: List of landmark indices to draw (defaults to USED_LANDMARKS)
    
    Returns:
        image: Image with used landmarks drawn
    """
    if used_landmark_indices is None:
        used_landmark_indices = USED_LANDMARKS
    
    if pose_landmarks is None:
        return image
    
    h, w = image.shape[:2]
    
    # Extract used landmarks in normalized coordinates
    used_landmarks_2d = []
    landmark_map = {}  # Map from used index to actual landmark index
    
    for i, landmark_idx in enumerate(used_landmark_indices):
        if landmark_idx < len(pose_landmarks.landmark):
            landmark = pose_landmarks.landmark[landmark_idx]
            used_landmarks_2d.append((landmark.x, landmark.y))
            landmark_map[i] = landmark_idx
    
    # Define connections between used landmarks
    # Only connect landmarks that are adjacent in the used list and physically connected
    used_connections = []
    # Head connections
    if 0 in used_landmark_indices and 2 in used_landmark_indices:
        used_connections.append((used_landmark_indices.index(0), used_landmark_indices.index(2)))
    if 0 in used_landmark_indices and 5 in used_landmark_indices:
        used_connections.append((used_landmark_indices.index(0), used_landmark_indices.index(5)))
    
    # Shoulder connection
    if 11 in used_landmark_indices and 12 in used_landmark_indices:
        used_connections.append((used_landmark_indices.index(11), used_landmark_indices.index(12)))
    
    # Left arm: shoulder -> elbow -> wrist
    if 11 in used_landmark_indices and 13 in used_landmark_indices:
        used_connections.append((used_landmark_indices.index(11), used_landmark_indices.index(13)))
    if 13 in used_landmark_indices and 15 in used_landmark_indices:
        used_connections.append((used_landmark_indices.index(13), used_landmark_indices.index(15)))
    
    # Right arm: shoulder -> elbow -> wrist
    if 12 in used_landmark_indices and 14 in used_landmark_indices:
        used_connections.append((used_landmark_indices.index(12), used_landmark_indices.index(14)))
    if 14 in used_landmark_indices and 16 in used_landmark_indices:
        used_connections.append((used_landmark_indices.index(14), used_landmark_indices.index(16)))
    
    # Torso: shoulders -> hips
    if 11 in used_landmark_indices and 23 in used_landmark_indices:
        used_connections.append((used_landmark_indices.index(11), used_landmark_indices.index(23)))
    if 12 in used_landmark_indices and 24 in used_landmark_indices:
        used_connections.append((used_landmark_indices.index(12), used_landmark_indices.index(24)))
    
    # Hip connection
    if 23 in used_landmark_indices and 24 in used_landmark_indices:
        used_connections.append((used_landmark_indices.index(23), used_landmark_indices.index(24)))
    
    # Left leg: hip -> knee -> ankle
    if 23 in used_landmark_indices and 25 in used_landmark_indices:
        used_connections.append((used_landmark_indices.index(23), used_landmark_indices.index(25)))
    if 25 in used_landmark_indices and 27 in used_landmark_indices:
        used_connections.append((used_landmark_indices.index(25), used_landmark_indices.index(27)))
    
    # Right leg: hip -> knee -> ankle
    if 24 in used_landmark_indices and 26 in used_landmark_indices:
        used_connections.append((used_landmark_indices.index(24), used_landmark_indices.index(26)))
    if 26 in used_landmark_indices and 28 in used_landmark_indices:
        used_connections.append((used_landmark_indices.index(26), used_landmark_indices.index(28)))
    
    # Draw connections with black lines
    for idx1, idx2 in used_connections:
        if idx1 < len(used_landmarks_2d) and idx2 < len(used_landmarks_2d):
            pt1 = (int(used_landmarks_2d[idx1][0] * w), int(used_landmarks_2d[idx1][1] * h))
            pt2 = (int(used_landmarks_2d[idx2][0] * w), int(used_landmarks_2d[idx2][1] * h))
            cv2.line(image, pt1, pt2, (0, 0, 0), 2)  # Black lines
    
    # Draw keypoints with red dots
    for x_norm, y_norm in used_landmarks_2d:
        x = int(x_norm * w)
        y = int(y_norm * h)
        cv2.circle(image, (x, y), 5, (0, 0, 255), -1)  # Red dots
        cv2.circle(image, (x, y), 8, (255, 255, 255), 1)  # White outline
    
    return image

def are_hands_raised(pose_landmarks, left_hand_landmarks=None, right_hand_landmarks=None) -> Tuple[bool, bool]:
    """
    Determine if left and right hands are raised based on wrist position relative to shoulders
    Uses pose landmarks directly (indices 15, 16 for wrists) since those are what's plotted
    
    Args:
        pose_landmarks: MediaPipe pose landmarks
        left_hand_landmarks: Optional MediaPipe left hand landmarks (not used, kept for compatibility)
        right_hand_landmarks: Optional MediaPipe right hand landmarks (not used, kept for compatibility)
    
    Returns:
        (left_raised, right_raised): Tuple of booleans indicating if each hand is raised
    """
    left_raised = False
    right_raised = False
    
    if pose_landmarks is None:
        return left_raised, right_raised
    
    landmarks = pose_landmarks.landmark
    
    # Check visibility of shoulders and wrists
    def is_visible(landmark_idx):
        if landmark_idx >= len(landmarks):
            return False
        return landmarks[landmark_idx].visibility > 0.5
    
    # Check left hand using pose landmarks (index 15 = left wrist, 11 = left shoulder)
    if len(landmarks) > 15 and is_visible(11) and is_visible(15):
        left_wrist_y = landmarks[15].y
        left_shoulder_y = landmarks[11].y
        # Hand is raised if wrist is significantly above shoulder
        # Using strict threshold (0.12) to avoid false positives - only show when clearly raised
        left_raised = left_wrist_y < left_shoulder_y - 0.12
    
    # Check right hand using pose landmarks (index 16 = right wrist, 12 = right shoulder)
    if len(landmarks) > 16 and is_visible(12) and is_visible(16):
        right_wrist_y = landmarks[16].y
        right_shoulder_y = landmarks[12].y
        # Hand is raised if wrist is significantly above shoulder
        # Using strict threshold (0.12) to avoid false positives - only show when clearly raised
        right_raised = right_wrist_y < right_shoulder_y - 0.12
    
    return left_raised, right_raised

def create_plane_visualization(pose_landmarks, image_shape: Tuple[int, int], validation_result: Optional[Dict] = None, target_size: Optional[Tuple[int, int]] = None, left_hand_landmarks=None, right_hand_landmarks=None) -> np.ndarray:
    """
    Create 2D plane visualization with normalized coordinates (0..1 range) and axis labels
    
    Args:
        pose_landmarks: MediaPipe pose landmarks
        image_shape: Original image shape (H, W)
        validation_result: Optional validation results from PyTorch model
        target_size: Target size (H, W) to match video dimensions
        left_hand_landmarks: Optional MediaPipe left hand landmarks (for filtering)
        right_hand_landmarks: Optional MediaPipe right hand landmarks (for filtering)
    
    Returns:
        plane_image: Visualization image with normalized 0..1 coordinates
    """
    # Use target size if provided, otherwise use image shape
    if target_size:
        plane_h, plane_w = target_size
    else:
        plane_h, plane_w = image_shape if image_shape else (640, 640)
    
    # Create a blank canvas matching video dimensions
    plane_image = np.ones((plane_h, plane_w, 3), dtype=np.uint8) * 240
    
    # Add padding for axis labels
    padding_left = 50
    padding_bottom = 50
    padding_top = 30
    padding_right = 20
    
    plot_x0 = padding_left
    plot_y0 = padding_top
    plot_w = plane_w - padding_left - padding_right
    plot_h = plane_h - padding_top - padding_bottom
    
    # Draw grid with normalized coordinates (0..1 range) - optimized with fewer lines
    grid_color = (200, 200, 200)
    num_grid_lines = 5  # Reduced from 10 for better performance
    
    for i in range(num_grid_lines + 1):
        # Vertical grid lines (X axis: 0..1)
        x_pos = plot_x0 + int((i / num_grid_lines) * plot_w)
        cv2.line(plane_image, (x_pos, plot_y0), (x_pos, plot_y0 + plot_h), grid_color, 1)
        
        # Horizontal grid lines (Y axis: 0..1)
        y_pos = plot_y0 + int((i / num_grid_lines) * plot_h)
        cv2.line(plane_image, (plot_x0, y_pos), (plot_x0 + plot_w, y_pos), grid_color, 1)
        
        # X-axis labels (0.0 to 1.0) - only show every other label for performance
        if i % 2 == 0 and i < num_grid_lines + 1:
            label_x = f"{i/num_grid_lines:.1f}"
            (text_w, text_h), _ = cv2.getTextSize(label_x, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
            cv2.putText(plane_image, label_x, 
                       (x_pos - text_w // 2, plane_h - padding_bottom + 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
        
        # Y-axis labels (0.0 to 1.0) - only show every other label for performance
        if i % 2 == 0 and i < num_grid_lines + 1:
            # Label to match MediaPipe: 0.0 at top, 1.0 at bottom
            label_y = f"{i/num_grid_lines:.1f}"  # 0.0 at top (y_norm=0), 1.0 at bottom (y_norm=1)
            (text_w, text_h), _ = cv2.getTextSize(label_y, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
            cv2.putText(plane_image, label_y,
                       (plot_x0 - text_w - 10, y_pos + text_h // 2),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    
    # Draw axis labels
    cv2.putText(plane_image, "X (0..1)", (plane_w // 2 - 30, plane_h - 10),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
    cv2.putText(plane_image, "Y (0..1)", (10, plane_h // 2),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
    
    if pose_landmarks is None:
        # Draw placeholder text
        text_x = plot_x0 + plot_w // 2 - 80
        text_y = plot_y0 + plot_h // 2
        cv2.putText(plane_image, "No pose detected", (text_x, text_y), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 100, 100), 2)
        return plane_image
    
    # Extract normalized coordinates (0..1 range) and convert to plot coordinates
    landmarks_2d_normalized = []
    for landmark in pose_landmarks.landmark:
        # Keep normalized coordinates (0..1)
        landmarks_2d_normalized.append((landmark.x, landmark.y))
    
    # Convert normalized coordinates to plot pixel coordinates
    # In MediaPipe: y=0 is top of image, y=1 is bottom of image
    # For standard plot: Y=0 should be at bottom, Y=1 at top
    # We want: y_norm=0 (top of image) -> Y=1.0 (top of plot), y_norm=1 (bottom of image) -> Y=0.0 (bottom of plot)
    landmarks_2d_plot = []
    for x_norm, y_norm in landmarks_2d_normalized:
        # X: 0..1 maps to plot_x0..(plot_x0+plot_w)
        # Y: Convert MediaPipe y (0=top, 1=bottom) to plot Y (0=bottom, 1=top)
        # MediaPipe: y=0 is top (head), y=1 is bottom (feet)
        # Plot: Y=1.0 at top, Y=0.0 at bottom (standard mathematical plot)
        # We want: y_norm=0 (head) -> top of plot (Y=1.0), y_norm=1 (feet) -> bottom (Y=0.0)
        # In pixel coords: plot_y0 is top, plot_y0+plot_h is bottom
        # So: y_norm=0 -> plot_y0 (top), y_norm=1 -> plot_y0+plot_h (bottom)
        # Simple mapping: y_plot = plot_y0 + int(y_norm * plot_h)
        x_plot = plot_x0 + int(x_norm * plot_w)
        y_plot = plot_y0 + int(y_norm * plot_h)  # y_norm=0 (head) -> top, y_norm=1 (feet) -> bottom
        landmarks_2d_plot.append((x_plot, y_plot))
    
    # Determine if hands are raised (using pose landmarks directly)
    left_raised, right_raised = are_hands_raised(pose_landmarks, left_hand_landmarks, right_hand_landmarks)
    
    # Additional safety: Also check if wrist landmarks are actually visible and valid
    landmarks = pose_landmarks.landmark
    if len(landmarks) > 15:
        # If left wrist (15) has low visibility, don't show left hand landmarks
        if landmarks[15].visibility < 0.5:
            left_raised = False
    if len(landmarks) > 16:
        # If right wrist (16) has low visibility, don't show right hand landmarks
        if landmarks[16].visibility < 0.5:
            right_raised = False
    
    # MediaPipe pose connections
    # Hand landmark indices: 15=left_wrist, 16=right_wrist, 17-22=hand landmarks
    POSE_CONNECTIONS = [
        (0, 1), (1, 2), (2, 3), (3, 7),
        (0, 4), (4, 5), (5, 6), (6, 8),
        (9, 10),
        (11, 12), (11, 13), (13, 15),  # Left arm (keep wrist connection)
        (12, 14), (14, 16),  # Right arm (keep wrist connection)
        (11, 23), (12, 24), (23, 24),
        (23, 25), (25, 27), (27, 29), (29, 31), (27, 31),
        (24, 26), (26, 28), (28, 30), (30, 32), (28, 32)
    ]
    
    # Add hand connections only if hands are raised
    if left_raised:
        POSE_CONNECTIONS.extend([(15, 17), (15, 19), (15, 21), (17, 19)])
    
    if right_raised:
        POSE_CONNECTIONS.extend([(16, 18), (16, 20), (16, 22), (18, 20)])
    
    # Draw connections
    for connection in POSE_CONNECTIONS:
        if connection[0] < len(landmarks_2d_plot) and connection[1] < len(landmarks_2d_plot):
            pt1 = landmarks_2d_plot[connection[0]]
            pt2 = landmarks_2d_plot[connection[1]]
            cv2.line(plane_image, pt1, pt2, (255, 100, 0), 2)
    
    # Draw keypoints (filter hand landmarks 17-22 if hands are not raised)
    for i, (x_plot, y_plot) in enumerate(landmarks_2d_plot):
        # Check visibility of landmark
        if i < len(pose_landmarks.landmark):
            landmark = pose_landmarks.landmark[i]
            # Skip if landmark has low visibility (less than 0.3)
            if hasattr(landmark, 'visibility') and landmark.visibility < 0.3:
                continue
        
        # Skip hand landmarks (17-22) if the corresponding hand is not raised
        if i == 17 or i == 19 or i == 21:  # Left hand landmarks
            if not left_raised:
                continue
        elif i == 18 or i == 20 or i == 22:  # Right hand landmarks
            if not right_raised:
                continue
        
        # Use validation confidence if available
        if validation_result and 'confidences' in validation_result:
            conf = validation_result['confidences'][i] if i < len(validation_result['confidences']) else 0.5
            color_intensity = int(conf * 255)
            color = (0, color_intensity, 255 - color_intensity)
        else:
            color = (0, 255, 0)
        
        cv2.circle(plane_image, (x_plot, y_plot), 5, color, -1)
        cv2.circle(plane_image, (x_plot, y_plot), 8, (255, 255, 255), 1)
    
    # Add confidence info if available
    if validation_result and 'avg_confidence' in validation_result:
        conf_text = f"Avg Confidence: {validation_result['avg_confidence']:.2%}"
        cv2.putText(plane_image, conf_text, (plot_x0, plot_y0 - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
        
        high_conf_text = f"High Conf: {validation_result['high_confidence_keypoints']}/{validation_result['detected_keypoints']}"
        cv2.putText(plane_image, high_conf_text, (plot_x0, plot_y0 + 20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
    
    return plane_image

# Page configuration
st.set_page_config(
    page_title="Body Tracker",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS for single-screen layout
st.markdown("""
    <style>
    .main {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem !important;
    }
    .stApp {
        background: transparent;
    }
    .block-container {
        padding-top: 1rem !important;
        padding-bottom: 0rem !important;
        max-width: 100% !important;
    }
    h1 {
        color: #1a1a1a;
        font-weight: 800;
        font-size: 2.5rem !important;
        margin: 0 0 0.5rem 0 !important;
        text-shadow: 2px 2px 4px rgba(255,255,255,0.3);
    }
    .stButton>button {
        border-radius: 30px;
        height: 45px;
        font-size: 1rem;
        font-weight: 600;
        border: none;
        box-shadow: 0 4px 15px rgba(0,0,0,0.2);
        transition: all 0.3s ease;
        background: rgba(255,255,255,0.9);
        color: #1a1a1a;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(0,0,0,0.3);
        background: rgba(255,255,255,1);
    }
    div[data-testid="stImage"] {
        border-radius: 15px;
        overflow: hidden;
        box-shadow: 0 8px 32px rgba(0,0,0,0.3);
    }
    .control-panel {
        background: rgba(255,255,255,0.95);
        backdrop-filter: blur(10px);
        border-radius: 15px;
        padding: 1rem;
        border: 1px solid rgba(255,255,255,0.2);
        height: 100%;
    }
    .status-badge {
        background: rgba(255,255,255,0.9);
        padding: 0.5rem 1rem;
        border-radius: 20px;
        color: #1a1a1a;
        font-weight: 600;
        text-align: center;
        margin: 0.3rem 0;
    }
    .stRadio > label {
        color: #1a1a1a !important;
        font-weight: 600;
        font-size: 0.9rem !important;
    }
    .stRadio > div {
        background: transparent;
        gap: 0.5rem;
    }
    .stRadio [role="radiogroup"] {
        gap: 0.5rem !important;
    }
    .stRadio label span {
        color: #1a1a1a !important;
    }
    .stMarkdown p {
        color: #1a1a1a !important;
    }
    .stMarkdown h3 {
        color: #1a1a1a !important;
    }
    .stSlider > label {
        color: #1a1a1a !important;
        font-weight: 600;
        font-size: 0.9rem !important;
    }
    .stFileUploader > label {
        color: #1a1a1a !important;
        font-weight: 600;
        font-size: 0.9rem !important;
    }
    .stFileUploader > div {
        background: rgba(255,255,255,0.5);
        border-radius: 10px;
        padding: 0.5rem;
    }
    .stProgress > div > div {
        background-color: rgba(0,0,0,0.1);
    }
    .stProgress > div > div > div {
        background: linear-gradient(90deg, #4facfe 0%, #00f2fe 100%);
    }
    div[data-testid="stExpander"] {
        background: rgba(255,255,255,0.5);
        border-radius: 10px;
        border: 1px solid rgba(0,0,0,0.1);
    }
    hr {
        margin: 0.5rem 0;
        border-color: rgba(0,0,0,0.1);
    }
    .demo-section {
        background: rgba(255,255,255,0.9);
        border-radius: 15px;
        padding: 1.5rem;
        margin-top: 1rem;
    }
    .demo-title {
        color: #667eea;
        font-size: 1.3rem;
        font-weight: 700;
        margin-bottom: 1rem;
        text-align: center;
    }
    </style>
""", unsafe_allow_html=True)

# Initialize session state
if 'run_webcam' not in st.session_state:
    st.session_state['run_webcam'] = False
if 'detect_face' not in st.session_state:
    st.session_state['detect_face'] = True
if 'detect_hands' not in st.session_state:
    st.session_state['detect_hands'] = True
if 'detect_pose' not in st.session_state:
    st.session_state['detect_pose'] = False
if 'confidence' not in st.session_state:
    st.session_state['confidence'] = 0.5
if 'pytorch_model' not in st.session_state:
    st.session_state['pytorch_model'] = None
if 'model_info' not in st.session_state:
    st.session_state['model_info'] = None
if 'use_pytorch' not in st.session_state:
    st.session_state['use_pytorch'] = True  # Enable by default

# Initialize hand position tracking for motion detection
if 'hand_motion_history' not in st.session_state:
    st.session_state['hand_motion_history'] = {'left': [], 'right': []}

# Initialize foot/ankle position tracking for walking detection
if 'foot_motion_history' not in st.session_state:
    st.session_state['foot_motion_history'] = {'left': [], 'right': []}

# Pre-initialize MediaPipe model at startup for instant access (no delay on first use)
if 'holistic_model' not in st.session_state:
    st.session_state['holistic_model'] = get_holistic_model(0.5)

# Auto-initialize PyTorch model for inference
if st.session_state['pytorch_model'] is None:
    model, model_info = load_pytorch_model()  # Load placeholder model automatically
    st.session_state['pytorch_model'] = model
    st.session_state['model_info'] = model_info

# Main layout - Left: Video + Plane, Right: Controls (narrower right panel)
left_col, right_col = st.columns([3.5, 1])

with left_col:
    st.markdown("<h1>🎯 Body Tracker with NN Inference</h1>", unsafe_allow_html=True)
    # Side-by-side video and plane detection
    video_plane_container = st.container()
    with video_plane_container:
        video_col, plane_col = st.columns(2)
        with video_col:
            st.markdown("<h3 style='text-align: center; color: #667eea;'>📹 Video Detection</h3>", unsafe_allow_html=True)
            frame_placeholder = st.empty()
        with plane_col:
            st.markdown("<h3 style='text-align: center; color: #667eea;'>🦴 Skeleton Plane</h3>", unsafe_allow_html=True)
            plane_placeholder = st.empty()

with right_col:
    st.markdown("<div class='control-panel'>", unsafe_allow_html=True)
    
    # Input source
    st.markdown("### 📍 Source")
    input_source = st.radio(
        "Select Input Source",
        ["📷 Webcam", "🖼️ Image", "🎬 Video"],
        label_visibility="collapsed"
    )
    
    st.markdown("---")
    
    # Detection toggles
    st.markdown("### 🎚️ Detection")
    
    # Face detection
    face_col1, face_col2 = st.columns([3, 1])
    with face_col1:
        st.markdown("<div style='background: rgba(255,255,255,0.8); padding: 0.8rem; border-radius: 25px; color: #1a1a1a; font-weight: 600;'>😊 Face</div>", unsafe_allow_html=True)
    with face_col2:
        if st.button("✅" if st.session_state['detect_face'] else "⭕", width='stretch', key="face"):
            st.session_state['detect_face'] = not st.session_state['detect_face']
            st.rerun()
    
    # Hands detection
    hands_col1, hands_col2 = st.columns([3, 1])
    with hands_col1:
        st.markdown("<div style='background: rgba(255,255,255,0.8); padding: 0.8rem; border-radius: 25px; color: #1a1a1a; font-weight: 600;'>👋 Hands</div>", unsafe_allow_html=True)
    with hands_col2:
        if st.button("✅" if st.session_state['detect_hands'] else "⭕", width='stretch', key="hands"):
            st.session_state['detect_hands'] = not st.session_state['detect_hands']
            st.rerun()
    
    # Pose detection
    pose_col1, pose_col2 = st.columns([3, 1])
    with pose_col1:
        st.markdown("<div style='background: rgba(255,255,255,0.8); padding: 0.8rem; border-radius: 25px; color: #1a1a1a; font-weight: 600;'>🧍 Pose</div>", unsafe_allow_html=True)
    with pose_col2:
        if st.button("✅" if st.session_state['detect_pose'] else "⭕", width='stretch', key="pose"):
            st.session_state['detect_pose'] = not st.session_state['detect_pose']
            st.rerun()
    
    st.markdown("---")
    
    # PyTorch Model Section
    # st.markdown("### 🤖 Neural Network Model")
    # use_pytorch = st.checkbox("Enable PyTorch Inference", value=st.session_state['use_pytorch'], key="use_pytorch_check")
    # st.session_state['use_pytorch'] = use_pytorch
    
    # Display model info
    # if st.session_state['model_info'] is not None:
    #     with st.expander("📊 Model Information"):
    #         info = st.session_state['model_info']
    #         st.write(f"**Input Shape:** {info['input_shape']}")
    #         st.write(f"**Keypoints:** {info['num_keypoints']}")
    #         st.write(f"**Device:** {info['device']}")
    #         st.write(f"**Status:** {'✅ Active' if use_pytorch else '⏸️ Disabled'}")
    #         st.write(f"**Model Type:** {'✅ Custom Model' if info['loaded'] else '⚠️ Placeholder Model'}")
    
    # st.markdown("---")
    
    # Settings
    # with st.expander("⚙️ Settings"):
    #     st.session_state['confidence'] = st.slider("Confidence", 0.3, 1.0, st.session_state['confidence'], 0.05, label_visibility="visible")
    #     if 'use_used_landmarks' not in st.session_state:
    #         st.session_state['use_used_landmarks'] = False
    #     st.session_state['use_used_landmarks'] = st.checkbox(
    #         "Use Only Key Landmarks (Black lines, Red dots)", 
    #         value=st.session_state['use_used_landmarks'],
    #         help="Draw only selected key landmarks with black lines and red dots"
    #     )
    
    # st.markdown("---")
    
    # Control buttons based on input source
    if input_source == "📷 Webcam":
        if not st.session_state['run_webcam']:
            if st.button("🚀 START", type="primary", width='stretch', key="start_btn"):
                st.session_state['run_webcam'] = True
                st.rerun()
        else:
            if st.button("⏹️ STOP", type="secondary", width='stretch', key="stop_btn"):
                st.session_state['run_webcam'] = False
                st.rerun()
    
    elif input_source == "🖼️ Image":
        uploaded_file = st.file_uploader("Upload Image", type=["jpg", "jpeg", "png"], label_visibility="visible")
    
    elif input_source == "🎬 Video":
        uploaded_video = st.file_uploader("Upload Video", type=["mp4", "avi", "mov"], label_visibility="visible")
    
    st.markdown("</div>", unsafe_allow_html=True)

# Drawing function
def draw_styled_landmarks(image, results, gesture_label: str = "", confidence: float = 0.0):
    if st.session_state['detect_face'] and results.face_landmarks:
        mp_drawing.draw_landmarks(
            image, results.face_landmarks, mp_holistic.FACEMESH_TESSELATION,
            mp_drawing.DrawingSpec(color=(255, 100, 200), thickness=1, circle_radius=1),
            mp_drawing.DrawingSpec(color=(255, 150, 200), thickness=1, circle_radius=1)
        )
    
    if st.session_state['detect_hands']:
        if results.right_hand_landmarks:
            mp_drawing.draw_landmarks(
                image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(80, 200, 255), thickness=3, circle_radius=3),
                mp_drawing.DrawingSpec(color=(0, 150, 255), thickness=3, circle_radius=2)
            )
        
        if results.left_hand_landmarks:
            mp_drawing.draw_landmarks(
                image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(150, 255, 100), thickness=3, circle_radius=3),
                mp_drawing.DrawingSpec(color=(100, 200, 50), thickness=3, circle_radius=2)
            )
    
    if st.session_state['detect_pose'] and results.pose_landmarks:
        # Option to use draw_used_landmarks for cleaner visualization
        if st.session_state.get('use_used_landmarks', False):
            image = draw_used_landmarks(image, results.pose_landmarks, USED_LANDMARKS)
        else:
            mp_drawing.draw_landmarks(
                image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(255, 180, 0), thickness=3, circle_radius=3),
                mp_drawing.DrawingSpec(color=(255, 150, 0), thickness=3, circle_radius=2)
            )
    
    # Add gesture label with confidence
    if gesture_label and gesture_label != "NO GESTURE":
        h, w = image.shape[:2]
        label_text = f"{gesture_label} {int(confidence * 100)}%"
        
        # Calculate text size
        font_scale = max(0.6, min(w, h) / 800)
        thickness = max(1, int(font_scale * 2))
        (text_width, text_height), baseline = cv2.getTextSize(
            label_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
        )
        
        # Draw background rectangle
        padding = 10
        rect_x = (w - text_width) // 2
        rect_y = h - text_height - padding - baseline
        cv2.rectangle(
            image,
            (rect_x - padding, rect_y - text_height - padding),
            (rect_x + text_width + padding, rect_y + baseline + padding),
            (255, 255, 0),  # Yellow background
            -1
        )
        
        # Draw text
        cv2.putText(
            image, label_text,
            (rect_x, rect_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (0, 0, 0),  # Black text
            thickness,
            cv2.LINE_AA
        )
    
    return image

# ---- WEBCAM PROCESSING (FASTER & ACCURATE) ----
if input_source == "📷 Webcam":
    if st.session_state['run_webcam']:
        # Use pre-initialized MediaPipe model (instant access, no delay)
        holistic = st.session_state.get('holistic_model')
        if holistic is None:
            holistic = get_holistic_model(st.session_state['confidence'])
            st.session_state['holistic_model'] = holistic
        
        # Initialize camera with optimized settings (non-blocking)
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)  # DirectShow backend for Windows (faster)
        
        # Set camera properties BEFORE reading frames (faster initialization)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reduce buffer for lower latency
        cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)  # Disable autofocus for faster startup
        
        if not cap.isOpened():
            frame_placeholder.error("😕 Couldn't access camera. Please check your camera settings.")
            st.session_state['run_webcam'] = False
        else:
            # Get model if PyTorch is enabled (already initialized)
            model = st.session_state.get('pytorch_model')
            model_info = st.session_state.get('model_info')
            
            # Frame skipping for expensive operations
            frame_count = 0
            validation_result = None  # Cache validation result
            
            # Read first frame immediately (no skipping needed with optimized camera)
            ret, frame = cap.read()
            if ret:
                # Process and display first frame immediately
                process_frame = cv2.resize(frame, (640, 480))
                image = cv2.cvtColor(process_frame, cv2.COLOR_BGR2RGB)
                results = holistic.process(image)
                gesture_label, gesture_confidence = recognize_gesture(results)
                image = draw_styled_landmarks(image, results, gesture_label, gesture_confidence)
                h, w = image.shape[:2]
                plane_image = create_plane_visualization(
                    results.pose_landmarks, 
                    image.shape[:2],
                    None,
                    target_size=(h, w),
                    left_hand_landmarks=results.left_hand_landmarks,
                    right_hand_landmarks=results.right_hand_landmarks
                )
                frame_placeholder.image(image, channels="RGB", width='stretch')
                plane_placeholder.image(plane_image, channels="RGB", width='stretch')
            
            while st.session_state['run_webcam']:
                ret, frame = cap.read()
                
                if not ret:
                    frame_placeholder.error("😕 Couldn't read from camera")
                    st.session_state['run_webcam'] = False
                    break
                
                # Process at lower resolution for speed
                process_frame = cv2.resize(frame, (640, 480))
                image = cv2.cvtColor(process_frame, cv2.COLOR_BGR2RGB)
                results = holistic.process(image)
                
                # Recognize gesture
                gesture_label, gesture_confidence = recognize_gesture(results)
                
                # Draw landmarks and gesture label
                image = draw_styled_landmarks(image, results, gesture_label, gesture_confidence)
                
                # Run PyTorch inference only every 5 frames (much faster)
                if st.session_state['use_pytorch'] and model is not None and model_info is not None:
                    if frame_count % 5 == 0:  # Every 5th frame
                        inference_result = run_model_inference(model, model_info, image)
                        if inference_result['success']:
                            validation_result = inference_result['validation']
                else:
                    validation_result = None
                
                # Create plane visualization (optimized - only update when needed)
                h, w = image.shape[:2]
                plane_image = create_plane_visualization(
                    results.pose_landmarks, 
                    image.shape[:2],
                    validation_result,
                    target_size=(h, w),  # Match video dimensions
                    left_hand_landmarks=results.left_hand_landmarks,
                    right_hand_landmarks=results.right_hand_landmarks
                )
                
                # Display side by side with same dimensions
                frame_placeholder.image(image, channels="RGB", width='stretch')
                plane_placeholder.image(plane_image, channels="RGB", width='stretch')
                
                frame_count += 1
            
            cap.release()
    else:
        # Show demo images ONLY when webcam is not running
        # Show demo images directly in the placeholders (no extra content below)
        try:
            pose_image = Image.open("human_bodu.png")
            frame_placeholder.image(pose_image, width='stretch')
        except:
            frame_placeholder.info("Click START to begin webcam tracking")
        
        try:
            hand_image = Image.open("face.png")
            plane_placeholder.image(hand_image, width='stretch')
        except:
            plane_placeholder.info("Provides fast and accurate detection")
        
        # Show features/instructions below when not running
        with left_col:
            st.markdown("""
            <div style='background: rgba(255,255,255,0.85); border-radius: 10px; padding: 1rem; margin-top: 1rem;'>
                <h3 style='color: #667eea; margin-top: 0;'>✨ Features</h3>
                <p style='color: #1a1a1a; margin: 0.5rem 0;'>🎯 <b>Real-time Detection:</b> Fast and accurate processing</p>
                <p style='color: #1a1a1a; margin: 0.5rem 0;'>🤖 <b>PyTorch Inference:</b> Load custom models for pose estimation</p>
                <p style='color: #1a1a1a; margin: 0.5rem 0;'>📊 <b>Gesture Recognition:</b> Waving hand, raised hand, pose labels with confidence</p>
                <p style='color: #1a1a1a; margin: 0.5rem 0;'>🦴 <b>Side-by-Side View:</b> Video and skeleton plane simultaneously</p>
            </div>
            """, unsafe_allow_html=True)

# ---- IMAGE PROCESSING ----
elif input_source == "🖼️ Image" and 'uploaded_file' in locals() and uploaded_file:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    holistic = get_holistic_model(st.session_state['confidence'])
    results = holistic.process(image_rgb)
    
    # Recognize gesture
    gesture_label, gesture_confidence = recognize_gesture(results)
    
    # Draw landmarks and gesture label
    output_image = draw_styled_landmarks(image_rgb.copy(), results, gesture_label, gesture_confidence)
    
    # Run PyTorch inference if enabled
    validation_result = None
    if st.session_state['use_pytorch']:
        model = st.session_state.get('pytorch_model')
        model_info = st.session_state.get('model_info')
        if model is not None and model_info is not None:
            inference_result = run_model_inference(model, model_info, image_rgb)
            if inference_result['success']:
                validation_result = inference_result['validation']
    
    # Get image dimensions for matching
    h, w = image_rgb.shape[:2]
    
    # Create plane visualization with matching dimensions
    plane_image = create_plane_visualization(
        results.pose_landmarks,
        image_rgb.shape[:2],
        validation_result,
        target_size=(h, w),  # Match image dimensions
        left_hand_landmarks=results.left_hand_landmarks,
        right_hand_landmarks=results.right_hand_landmarks
    )
    
    # Display side by side with same dimensions
    frame_placeholder.image(output_image, channels="RGB", width='stretch')
    plane_placeholder.image(plane_image, channels="RGB", width='stretch')

elif input_source == "🖼️ Image":
    # Show demo images when no image is uploaded
    try:
        pose_image = Image.open("human_bodu.png")
        frame_placeholder.image(pose_image, width='stretch')
    except:
        frame_placeholder.info("Upload an image to get started")
    
    try:
        hand_image = Image.open("face.png")
        plane_placeholder.image(hand_image, width='stretch')
    except:
        plane_placeholder.info("Works with JPG, JPEG, PNG files")
    
    # Show features/instructions below when no image uploaded
    with left_col:
        st.markdown("""
        <div style='background: rgba(255,255,255,0.85); border-radius: 10px; padding: 1rem; margin-top: 1rem;'>
            <h3 style='color: #667eea; margin-top: 0;'>✨ Features</h3>
            <p style='color: #1a1a1a; margin: 0.5rem 0;'>🎯 <b>Real-time Detection:</b> Fast and accurate processing</p>
            <p style='color: #1a1a1a; margin: 0.5rem 0;'>🤖 <b>PyTorch Inference:</b> Load custom models for pose estimation</p>
            <p style='color: #1a1a1a; margin: 0.5rem 0;'>📊 <b>Gesture Recognition:</b> Waving hand, raised hand, pose labels with confidence</p>
            <p style='color: #1a1a1a; margin: 0.5rem 0;'>🦴 <b>Side-by-Side View:</b> Video and skeleton plane simultaneously</p>
        </div>
        """, unsafe_allow_html=True)

# ---- VIDEO PROCESSING ----
elif input_source == "🎬 Video" and 'uploaded_video' in locals() and uploaded_video:
    tfile = tempfile.NamedTemporaryFile(delete=False)
    tfile.write(uploaded_video.read())
    
    cap = cv2.VideoCapture(tfile.name)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)  # Get original video FPS
    frame_delay = 1.0 / fps if fps > 0 else 0.033  # Calculate delay between frames (default 30fps if unknown)
    
    frame_count = 0
    
    progress_bar = st.progress(0)
    
    holistic = get_holistic_model(st.session_state['confidence'])
    
    # Get model if PyTorch is enabled
    model = st.session_state.get('pytorch_model')
    model_info = st.session_state.get('model_info')
    
    # Track start time for frame timing
    start_time = time.time()
    
    while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            # Calculate when this frame should be displayed
            target_time = start_time + (frame_count * frame_delay)
            current_time = time.time()
            
            # Sleep if we're processing too fast (to maintain original speed)
            if current_time < target_time:
                time.sleep(target_time - current_time)
            
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = holistic.process(image)
            
            # Recognize gesture
            gesture_label, gesture_confidence = recognize_gesture(results)
            
            # Draw landmarks and gesture label
            image = draw_styled_landmarks(image, results, gesture_label, gesture_confidence)
            
            # Run PyTorch inference if enabled
            validation_result = None
            if st.session_state['use_pytorch'] and model is not None and model_info is not None:
                inference_result = run_model_inference(model, model_info, image)
                if inference_result['success']:
                    validation_result = inference_result['validation']
            
            # Get image dimensions for matching
            h, w = image.shape[:2]
            
            # Create plane visualization with matching dimensions
            plane_image = create_plane_visualization(
                results.pose_landmarks,
                image.shape[:2],
                validation_result,
                target_size=(h, w),  # Match video dimensions
                left_hand_landmarks=results.left_hand_landmarks,
                right_hand_landmarks=results.right_hand_landmarks
            )
            
            # Display side by side with same dimensions
            frame_placeholder.image(image, channels="RGB", width='stretch')
            plane_placeholder.image(plane_image, channels="RGB", width='stretch')
            
            frame_count += 1
            progress_bar.progress(frame_count / total_frames)
    
    cap.release()
    st.success("🎉 Video processing complete!")

elif input_source == "🎬 Video":
    # Show demo images when no video is uploaded
    try:
        pose_image = Image.open("human_bodu.png")
        frame_placeholder.image(pose_image, width='stretch')
    except:
        frame_placeholder.info("Upload a video file to process")
    
    try:
        hand_image = Image.open("face.png")
        plane_placeholder.image(hand_image, width='stretch')
    except:
        plane_placeholder.info("Supports MP4, AVI, MOV formats")
    
    # Show features/instructions below when no video uploaded
    with left_col:
        st.markdown("""
        <div style='background: rgba(255,255,255,0.85); border-radius: 10px; padding: 1rem; margin-top: 1rem;'>
            <h3 style='color: #667eea; margin-top: 0;'>✨ Features</h3>
            <p style='color: #1a1a1a; margin: 0.5rem 0;'>🎯 <b>Real-time Detection:</b> Fast and accurate processing</p>
            <p style='color: #1a1a1a; margin: 0.5rem 0;'>🤖 <b>PyTorch Inference:</b> Load custom models for pose estimation</p>
            <p style='color: #1a1a1a; margin: 0.5rem 0;'>📊 <b>Gesture Recognition:</b> Waving hand, raised hand, pose labels with confidence</p>
            <p style='color: #1a1a1a; margin: 0.5rem 0;'>🦴 <b>Side-by-Side View:</b> Video and skeleton plane simultaneously</p>
        </div>
        """, unsafe_allow_html=True)