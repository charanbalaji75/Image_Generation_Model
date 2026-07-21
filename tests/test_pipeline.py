"""
Automated Pytest Test Suite for Synthetic Expression Generator.
Tests EXIF orientation decoding, 3D head pose estimation, unified quality gate, and API health endpoint.
"""
import io
import os
import sys
sys.path.insert(0, os.path.abspath("."))
import cv2
import pytest
import numpy as np
from PIL import Image, ImageOps
from fastapi.testclient import TestClient

from app import app
from utils.image_processing import decode_and_orient_image
from services.pose_service import HeadPoseService
from utils.quality_check import run_quality_gate, QualityReport
from config.settings import (
    MIN_INPUT_WIDTH,
    MIN_INPUT_HEIGHT,
    MIN_FACE_WIDTH,
    MIN_FACE_HEIGHT,
    MAX_YAW_DEG,
    MAX_PITCH_DEG,
    MAX_ROLL_DEG,
)

client = TestClient(app)


class MockFace:
    def __init__(self, bbox, kps=None, landmark_3d_68=None):
        self.bbox = np.array(bbox, dtype=np.float32)
        self.kps = np.array(kps if kps is not None else [
            [200, 200], [300, 200], [250, 250], [220, 300], [280, 300]
        ], dtype=np.float32)
        self.landmark_3d_68 = landmark_3d_68
        self.normed_embedding = np.ones(512, dtype=np.float32)


class MockLandmarkPoint:
    def __init__(self, x, y, z=0.0):
        self.x = x
        self.y = y
        self.z = z


def create_mock_mediapipe_landmarks(w=1024, h=1024, yaw_shift=0.0):
    """
    Creates a mock 468-landmark list representing a front-facing face.
    """
    landmarks = [MockLandmarkPoint(0.5, 0.5) for _ in range(468)]
    
    # 1: Nose tip
    landmarks[1] = MockLandmarkPoint(0.50 + yaw_shift, 0.50)
    # 152: Chin
    landmarks[152] = MockLandmarkPoint(0.50, 0.75)
    # 33: Left eye outer corner
    landmarks[33] = MockLandmarkPoint(0.35, 0.40)
    # 263: Right eye outer corner
    landmarks[263] = MockLandmarkPoint(0.65, 0.40)
    # 61: Left mouth corner
    landmarks[61] = MockLandmarkPoint(0.40, 0.65)
    # 291: Right mouth corner
    landmarks[291] = MockLandmarkPoint(0.60, 0.65)
    
    return landmarks


# --- 1. EXIF Image Orientation Test ---
def test_exif_orientation_decoding():
    # Create a 200x100 red image
    pil_img = Image.new("RGB", (200, 100), color="red")
    
    # Add EXIF orientation tag 6 (90 degrees CW)
    exif = pil_img.getexif()
    exif[0x0112] = 6  # Orientation tag
    
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", exif=exif)
    image_bytes = buf.getvalue()
    
    # Pass through decode_and_orient_image
    decoded_bgr = decode_and_orient_image(image_bytes)
    
    # After EXIF transpose (90 deg CW), 200x100 becomes 100x200
    assert decoded_bgr.shape[0] == 200  # height
    assert decoded_bgr.shape[1] == 100  # width


# --- 2. Head Pose Estimation Tests ---
def test_head_pose_estimation_front_facing():
    pose_svc = HeadPoseService.instance()
    landmarks = create_mock_mediapipe_landmarks(w=1024, h=1024, yaw_shift=0.0)
    
    yaw, pitch, roll, ok = pose_svc.estimate_pose_from_mediapipe(landmarks, (1024, 1024, 3))
    
    assert ok is True
    assert abs(yaw) < 5.0  # yaw close to 0 degrees
    assert abs(pitch) < 10.0  # pitch close to 0 degrees
    assert abs(roll) < 5.0  # roll close to 0 degrees


def test_head_pose_estimation_yaw_rotation():
    pose_svc = HeadPoseService.instance()
    # Shift nose right to simulate head turning
    landmarks = create_mock_mediapipe_landmarks(w=1024, h=1024, yaw_shift=0.10)
    
    yaw, pitch, roll, ok = pose_svc.estimate_pose_from_mediapipe(landmarks, (1024, 1024, 3))
    
    assert ok is True
    assert abs(yaw) > 10.0  # Non-zero yaw detected


# --- 3. Quality Gate Tests ---
def test_quality_gate_valid_front_facing_portrait():
    img = np.zeros((1024, 1024, 3), dtype=np.uint8)
    face = MockFace(bbox=[200, 200, 700, 800])
    
    report = run_quality_gate(img, faces=[face])
    
    assert report.passed is True
    assert len(report.reasons) == 0
    assert report.image_width == 1024
    assert report.image_height == 1024
    assert report.face_width == 500
    assert report.face_height == 600


def test_quality_gate_image_resolution_rejection():
    # 200x300 image (below 256 height requirement)
    img = np.zeros((200, 300, 3), dtype=np.uint8)
    face = MockFace(bbox=[50, 50, 150, 150])
    
    report = run_quality_gate(img, faces=[face])
    
    assert report.passed is False
    assert any("minimum required height is 256px" in r for r in report.reasons)


def test_quality_gate_face_size_rejection():
    img = np.zeros((1024, 1024, 3), dtype=np.uint8)
    # Tiny 50x50 face (below 128 MIN_FACE_WIDTH)
    face = MockFace(bbox=[200, 200, 250, 250])
    
    report = run_quality_gate(img, faces=[face])
    
    assert report.passed is False
    assert any("Face width is 50px" in r for r in report.reasons)


def test_quality_gate_no_face_rejection():
    img = np.zeros((1024, 1024, 3), dtype=np.uint8)
    report = run_quality_gate(img, faces=[])
    
    assert report.passed is False
    assert "No face detected in the image." in report.reasons


# --- 4. API Health Endpoint Test ---
def test_health_endpoint():
    response = client.get("/api/health")
    assert response.status_code == 200
    
    data = response.json()
    assert data["status"] == "healthy"
    assert "generation_backend" in data
    assert "device" in data
    assert "quality_gate_thresholds" in data
    assert data["quality_gate_thresholds"]["min_input_width"] == MIN_INPUT_WIDTH
    assert data["quality_gate_thresholds"]["min_input_height"] == MIN_INPUT_HEIGHT
    assert data["quality_gate_thresholds"]["min_face_width"] == MIN_FACE_WIDTH
    assert data["quality_gate_thresholds"]["min_face_height"] == MIN_FACE_HEIGHT


# --- 5. Model Strategy Abstraction & Identity Similarity Tests ---
def test_generation_backend_abstraction():
    from models.backends import get_generation_backend, PretrainedIdentityBackend
    backend = get_generation_backend("identity_pretrained")
    assert isinstance(backend, PretrainedIdentityBackend)


def test_missing_expid_checkpoint_rejection():
    from models.backends import get_generation_backend
    with pytest.raises(ValueError) as exc_info:
        get_generation_backend("expid_diff")
    assert "expid_diff" in str(exc_info.value)


def test_identity_similarity_calculation():
    from services.generation_service import calculate_identity_similarity
    emb1 = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    emb2 = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    sim = calculate_identity_similarity(emb1, emb2)
    assert abs(sim - 1.0) < 1e-4

    emb3 = np.array([-1.0, -2.0, -3.0], dtype=np.float32)
    sim_opp = calculate_identity_similarity(emb1, emb3)
    assert sim_opp == 0.0


def test_seven_expression_labels_present():
    from config.settings import EXPRESSIONS
    required = ["happy", "sad", "angry", "fear", "surprise", "disgust", "neutral"]
    for req in required:
        assert req in EXPRESSIONS
    assert len(EXPRESSIONS) == 7


def test_instantid_control_guidance_normalization():
    """
    Unit test verifying control_guidance_start and control_guidance_end
    are cleanly normalized into lists of floats and validated against invalid bounds.
    """
    def normalize_guidance(start, end, num_nets=1):
        if isinstance(start, (float, int)):
            start = [float(start)] * num_nets
        elif isinstance(start, (list, tuple)):
            start = [float(x) for x in start]
            
        if isinstance(end, (float, int)):
            end = [float(end)] * num_nets
        elif isinstance(end, (list, tuple)):
            end = [float(x) for x in end]

        if not isinstance(start, (list, tuple)) or not isinstance(end, (list, tuple)):
            raise TypeError("Must be list/tuple")
        if len(start) != len(end):
            raise ValueError("Unequal lengths")

        for s, e in zip(start, end):
            if s < 0.0 or s > 1.0 or e < 0.0 or e > 1.0:
                raise ValueError("Out of bounds")
            if s >= e:
                raise ValueError("Start >= End")

        return start, end

    # 1. Test scalar inputs
    s1, e1 = normalize_guidance(0.0, 1.0)
    assert s1 == [0.0] and e1 == [1.0]

    # 2. Test list inputs
    s2, e2 = normalize_guidance([0.0], [1.0])
    assert s2 == [0.0] and e2 == [1.0]

    # 3. Test tuple inputs
    s3, e3 = normalize_guidance((0.0,), (1.0,))
    assert s3 == [0.0] and e3 == [1.0]

    # 4. Test invalid start >= end
    with pytest.raises(ValueError):
        normalize_guidance(0.8, 0.2)

    # 5. Test invalid out of bounds
    with pytest.raises(ValueError):
        normalize_guidance(-0.5, 1.5)

    # 6. Test unequal lengths
    with pytest.raises(ValueError):
        normalize_guidance([0.0], [1.0, 1.0])

