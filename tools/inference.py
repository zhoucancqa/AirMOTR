"""
AirMOTR Inference Demo Script

Usage:
    python tools/inference.py \
        --config configs/airmotr_config.yaml \
        --input path/to/video_or_image \
        --output path/to/output/ \
        --device cuda:0 \
        --score-threshold 0.5
"""

import argparse
import os
import sys
import time

import cv2
import numpy as np
import torch
import yaml
from PIL import Image
from torchvision import transforms

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from models import AirMOTR


def load_config(config_path):
    """Load YAML configuration file."""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


def build_model(config, device):
    """Build AirMOTR model from config."""
    model = AirMOTR(config)
    model = model.to(device)
    model.eval()
    return model


def preprocess_image(image, min_size=800, max_size=1333):
    """Preprocess image for inference.
    
    Args:
        image: numpy array (H, W, 3) BGR
        min_size: minimum side length
        max_size: maximum side length
    
    Returns:
        tensor: (1, 3, H', W') preprocessed image tensor
        scale: float, resize scale factor
    """
    h, w = image.shape[:2]
    
    # Compute resize scale
    scale = min(min_size / min(h, w), max_size / max(h, w))
    new_h, new_w = int(h * scale), int(w * scale)
    
    # Resize
    image = cv2.resize(image, (new_w, new_h))
    
    # Convert BGR to RGB
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Normalize
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    
    tensor = transform(image).unsqueeze(0)
    
    return tensor, scale


def draw_detections(image, boxes, scores, labels=None, threshold=0.5):
    """Draw detection boxes on image.
    
    Args:
        image: numpy array (H, W, 3) BGR
        boxes: (N, 4) normalized boxes (cx, cy, w, h)
        scores: (N,) confidence scores
        labels: (N,) class labels (optional)
        threshold: score threshold
    
    Returns:
        image: annotated image
    """
    h, w = image.shape[:2]
    
    colors = [
        (0, 255, 0),    # Green - person
        (255, 0, 0),    # Blue - airplane
        (0, 0, 255),    # Red - truck
    ]
    
    class_names = ["person", "airplane", "truck"]
    
    for i in range(len(scores)):
        if scores[i] < threshold:
            continue
        
        # Convert from (cx, cy, w, h) to (x1, y1, x2, y2)
        cx, cy, bw, bh = boxes[i]
        x1 = int((cx - bw / 2) * w)
        y1 = int((cy - bh / 2) * h)
        x2 = int((cx + bw / 2) * w)
        y2 = int((cy + bh / 2) * h)
        
        # Clamp to image bounds
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        
        label_idx = int(labels[i]) if labels is not None else 0
        color = colors[label_idx % len(colors)]
        label_text = class_names[label_idx % len(class_names)]
        
        # Draw box
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        
        # Draw label
        text = f"{label_text}: {scores[i]:.2f}"
        text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
        cv2.rectangle(image, (x1, y1 - text_size[1] - 4), (x1 + text_size[0], y1), color, -1)
        cv2.putText(image, text, (x1, y1 - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    return image


def process_image(model, image_path, device, config, output_dir=None):
    """Process a single image."""
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Could not read image {image_path}")
        return
    
    inf_cfg = config.get("inference", {})
    min_size, max_size = inf_cfg.get("input_size", [800, 1333])
    threshold = inf_cfg.get("score_threshold", 0.5)
    
    # Preprocess
    tensor, scale = preprocess_image(image, min_size, max_size)
    tensor = tensor.to(device)
    
    # Inference
    start_time = time.time()
    with torch.no_grad():
        results = model.inference(tensor, score_threshold=threshold)
    elapsed = time.time() - start_time
    
    print(f"Inference time: {elapsed * 1000:.1f} ms ({1.0/elapsed:.1f} FPS)")
    
    if len(results) > 0:
        result = results[0]
        boxes = result["boxes"].cpu().numpy()
        scores = result["scores"].cpu().numpy()
        labels = result["labels"].cpu().numpy()
        
        print(f"Detected {len(scores)} objects")
        
        # Draw results
        annotated = draw_detections(image.copy(), boxes, scores, labels, threshold)
        
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            out_path = os.path.join(output_dir, os.path.basename(image_path))
            cv2.imwrite(out_path, annotated)
            print(f"Saved result to {out_path}")
        
        return annotated
    
    return image


def process_video(model, video_path, device, config, output_dir=None):
    """Process a video file with tracking."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}")
        return
    
    inf_cfg = config.get("inference", {})
    min_size, max_size = inf_cfg.get("input_size", [800, 1333])
    threshold = inf_cfg.get("score_threshold", 0.5)
    
    # Video writer
    writer = None
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        fps = cap.get(cv2.CAP_PROP_FPS)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        out_path = os.path.join(output_dir, "output_" + os.path.basename(video_path))
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(out_path, fourcc, fps, (w, h))
    
    prev_tensor = None
    frame_count = 0
    total_time = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        tensor, scale = preprocess_image(frame, min_size, max_size)
        tensor = tensor.to(device)
        
        start_time = time.time()
        with torch.no_grad():
            results = model.inference(tensor, prev_images=prev_tensor, score_threshold=threshold)
        elapsed = time.time() - start_time
        total_time += elapsed
        
        if len(results) > 0:
            result = results[0]
            boxes = result["boxes"].cpu().numpy()
            scores = result["scores"].cpu().numpy()
            labels = result["labels"].cpu().numpy()
            
            annotated = draw_detections(frame.copy(), boxes, scores, labels, threshold)
        else:
            annotated = frame
        
        # Display FPS
        fps_text = f"FPS: {1.0 / elapsed:.1f}"
        cv2.putText(annotated, fps_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        if writer:
            writer.write(annotated)
        
        prev_tensor = tensor
        
        if frame_count % 100 == 0:
            avg_fps = frame_count / total_time
            print(f"Frame {frame_count}: Avg FPS = {avg_fps:.1f}")
    
    cap.release()
    if writer:
        writer.release()
        print(f"Saved video to {out_path}")
    
    avg_fps = frame_count / total_time if total_time > 0 else 0
    print(f"Processed {frame_count} frames at {avg_fps:.1f} avg FPS")


def main():
    parser = argparse.ArgumentParser(description="AirMOTR Inference Demo")
    parser.add_argument("--config", type=str, default="configs/airmotr_config.yaml",
                        help="Path to config file")
    parser.add_argument("--input", type=str, required=True,
                        help="Path to input image or video")
    parser.add_argument("--output", type=str, default=None,
                        help="Output directory for results")
    parser.add_argument("--device", type=str, default="cuda:0",
                        help="Device (cuda:0 or cpu)")
    parser.add_argument("--score-threshold", type=float, default=0.5,
                        help="Detection score threshold")
    args = parser.parse_args()
    
    # Load config
    config = load_config(args.config)
    
    # Override threshold
    if "inference" not in config:
        config["inference"] = {}
    config["inference"]["score_threshold"] = args.score_threshold
    
    # Setup device
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Build model
    print("Building AirMOTR model...")
    model = build_model(config, device)
    
    num_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Model parameters: {num_params:.1f}M")
    
    # Process input
    input_path = args.input
    
    if input_path.lower().endswith((".mp4", ".avi", ".mov", ".mkv")):
        process_video(model, input_path, device, config, args.output)
    elif input_path.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
        process_image(model, input_path, device, config, args.output)
    else:
        print(f"Unsupported input format: {input_path}")


if __name__ == "__main__":
    main()
