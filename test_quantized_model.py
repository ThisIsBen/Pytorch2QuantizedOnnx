"""
YOLO Quantized Model Testing and Visualization Script

This script tests the quantized ONNX models on sample images,
displays detections, saves annotated images, and reports metrics.
"""

import os
import time
import glob
import numpy as np
import cv2
from pathlib import Path
from typing import List, Tuple, Dict, Any

import onnxruntime as ort


# COCO class names (YOLOv11 default classes)
COCO_CLASSES = ["Pedestrian", "AGV", "PalletJet", "Trolley"]

# Generate random colors for each class
np.random.seed(42)
COLORS = np.random.randint(0, 255, size=(len(COCO_CLASSES), 3), dtype=np.uint8)


class YOLOONNXInference:
    """YOLO ONNX model inference class."""
    
    def __init__(self, model_path: str, input_size: int, conf_threshold: float = 0.25, 
                 iou_threshold: float = 0.45):
        """
        Initialize the YOLO ONNX inference engine.
        
        Args:
            model_path: Path to the ONNX model
            input_size: Input image size (assumes square)
            conf_threshold: Confidence threshold for detections
            iou_threshold: IoU threshold for NMS
        """
        self.model_path = model_path
        self.input_size = input_size
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        
        # Create ONNX Runtime session
        print(f"Loading model: {model_path}")
        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        
        self.session = ort.InferenceSession(
            model_path,
            sess_options=sess_options,
            providers=['CPUExecutionProvider']
        )
        
        # Get input/output names
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]
        
        # Get model size
        self.model_size_mb = os.path.getsize(model_path) / (1024 * 1024)
        
        print(f"  Input name: {self.input_name}")
        print(f"  Output names: {self.output_names}")
        print(f"  Model size: {self.model_size_mb:.2f} MB")
    
    def preprocess(self, image: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int], Tuple[float, float]]:
        """
        Preprocess image for YOLO inference.
        
        Args:
            image: Input image in BGR format
            
        Returns:
            Tuple of (preprocessed tensor, original size, scale factors)
        """
        original_size = (image.shape[1], image.shape[0])  # (width, height)
        
        # Resize to model input size
        resized = cv2.resize(image, (self.input_size, self.input_size))
        
        # Calculate scale factors for box coordinate conversion
        scale_x = original_size[0] / self.input_size
        scale_y = original_size[1] / self.input_size
        
        # Convert BGR to RGB
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        
        # Normalize to [0, 1]
        normalized = rgb.astype(np.float32) / 255.0
        
        # Transpose from HWC to CHW
        transposed = np.transpose(normalized, (2, 0, 1))
        
        # Add batch dimension
        batched = np.expand_dims(transposed, axis=0)
        
        return batched, original_size, (scale_x, scale_y)
    
    def postprocess(self, outputs: np.ndarray, original_size: Tuple[int, int], 
                    scale: Tuple[float, float]) -> List[Dict[str, Any]]:
        """
        Post-process YOLO outputs to get detections.
        
        Args:
            outputs: Raw model outputs
            original_size: Original image size (width, height)
            scale: Scale factors (scale_x, scale_y)
            
        Returns:
            List of detection dictionaries
        """
        # YOLOv11 output shape: [1, num_classes + 4, num_predictions]
        # Transpose to [num_predictions, num_classes + 4]
        predictions = outputs[0].T
        
        # Extract boxes and class scores
        boxes = predictions[:, :4]  # x_center, y_center, width, height
        class_scores = predictions[:, 4:]
        
        # Get max class score and class id for each prediction
        max_scores = np.max(class_scores, axis=1)
        class_ids = np.argmax(class_scores, axis=1)
        
        # Filter by confidence threshold
        mask = max_scores >= self.conf_threshold
        boxes = boxes[mask]
        max_scores = max_scores[mask]
        class_ids = class_ids[mask]
        
        if len(boxes) == 0:
            return []
        
        # Convert from center format to corner format
        x_center, y_center, width, height = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        x1 = x_center - width / 2
        y1 = y_center - height / 2
        x2 = x_center + width / 2
        y2 = y_center + height / 2
        
        # Scale to original image size
        x1 = x1 * scale[0]
        y1 = y1 * scale[1]
        x2 = x2 * scale[0]
        y2 = y2 * scale[1]
        
        # Clip to image bounds
        x1 = np.clip(x1, 0, original_size[0])
        y1 = np.clip(y1, 0, original_size[1])
        x2 = np.clip(x2, 0, original_size[0])
        y2 = np.clip(y2, 0, original_size[1])
        
        # Stack boxes for NMS
        boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1)
        
        # Apply NMS
        indices = self._nms(boxes_xyxy, max_scores, self.iou_threshold)
        
        # Build detection list
        detections = []
        for idx in indices:
            detections.append({
                'bbox': [float(x1[idx]), float(y1[idx]), float(x2[idx]), float(y2[idx])],
                'confidence': float(max_scores[idx]),
                'class_id': int(class_ids[idx]),
                'class_name': COCO_CLASSES[class_ids[idx]] if class_ids[idx] < len(COCO_CLASSES) else f'class_{class_ids[idx]}'
            })
        
        return detections
    
    def _nms(self, boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> List[int]:
        """
        Apply Non-Maximum Suppression.
        
        Args:
            boxes: Boxes in xyxy format
            scores: Confidence scores
            iou_threshold: IoU threshold
            
        Returns:
            List of indices to keep
        """
        x1 = boxes[:, 0]
        y1 = boxes[:, 1]
        x2 = boxes[:, 2]
        y2 = boxes[:, 3]
        
        areas = (x2 - x1) * (y2 - y1)
        order = scores.argsort()[::-1]
        
        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)
            
            if order.size == 1:
                break
            
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            
            w = np.maximum(0, xx2 - xx1)
            h = np.maximum(0, yy2 - yy1)
            intersection = w * h
            
            iou = intersection / (areas[i] + areas[order[1:]] - intersection + 1e-6)
            
            mask = iou <= iou_threshold
            order = order[1:][mask]
        
        return keep
    
    def infer(self, image: np.ndarray) -> Tuple[List[Dict[str, Any]], float]:
        """
        Run inference on an image.
        
        Args:
            image: Input image in BGR format
            
        Returns:
            Tuple of (detections list, inference time in ms)
        """
        # Preprocess
        input_tensor, original_size, scale = self.preprocess(image)
        
        # Run inference
        start_time = time.perf_counter()
        outputs = self.session.run(self.output_names, {self.input_name: input_tensor})
        inference_time = (time.perf_counter() - start_time) * 1000  # Convert to ms
        
        # Postprocess
        detections = self.postprocess(outputs[0], original_size, scale)
        
        return detections, inference_time


def draw_detections(image: np.ndarray, detections: List[Dict[str, Any]]) -> np.ndarray:
    """
    Draw bounding boxes and labels on the image.
    
    Args:
        image: Input image
        detections: List of detection dictionaries
        
    Returns:
        Annotated image
    """
    annotated = image.copy()
    
    for det in detections:
        bbox = det['bbox']
        class_id = det['class_id']
        class_name = det['class_name']
        confidence = det['confidence']
        
        # Get color for this class
        color = tuple(int(c) for c in COLORS[class_id % len(COLORS)])
        
        # Draw bounding box
        x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        
        # Draw label background
        label = f"{class_name}: {confidence:.2f}"
        (label_width, label_height), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
        )
        cv2.rectangle(
            annotated, 
            (x1, y1 - label_height - baseline - 5), 
            (x1 + label_width, y1), 
            color, 
            -1
        )
        
        # Draw label text
        cv2.putText(
            annotated, label, (x1, y1 - baseline - 2),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1
        )
    
    return annotated


def test_model(model_path: str, input_size: int, image_folder: str, 
               output_folder: str, display: bool = True) -> Dict[str, Any]:
    """
    Test a model on all images in a folder.
    
    Args:
        model_path: Path to ONNX model
        input_size: Model input size
        image_folder: Folder containing test images
        output_folder: Folder to save annotated images
        display: Whether to display images interactively
        
    Returns:
        Dictionary with test metrics
    """
    # Create inference engine
    engine = YOLOONNXInference(model_path, input_size)
    
    # Create output folder
    os.makedirs(output_folder, exist_ok=True)
    
    # Get image files
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp']
    image_files = []
    for ext in image_extensions:
        image_files.extend(glob.glob(os.path.join(image_folder, ext)))
    
    # Limit to first 20 images for testing
    image_files = sorted(image_files)[:20]
    
    print(f"\nTesting on {len(image_files)} images...")
    
    # Metrics
    total_inference_time = 0
    total_detections = 0
    inference_times = []
    
    for i, image_path in enumerate(image_files):
        print(f"\nProcessing [{i+1}/{len(image_files)}]: {os.path.basename(image_path)}")
        
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            print(f"  Warning: Could not load image")
            continue
        
        # Run inference
        detections, inference_time = engine.infer(image)
        
        # Update metrics
        total_inference_time += inference_time
        total_detections += len(detections)
        inference_times.append(inference_time)
        
        print(f"  Detections: {len(detections)}")
        print(f"  Inference time: {inference_time:.2f} ms")
        
        # Print detection details
        for det in detections:
            print(f"    - {det['class_name']}: {det['confidence']:.2f}")
        
        # Draw detections
        annotated = draw_detections(image, detections)
        
        # Save annotated image
        output_filename = f"{Path(model_path).stem}_{os.path.basename(image_path)}"
        output_path = os.path.join(output_folder, output_filename)
        cv2.imwrite(output_path, annotated)
        
        # Display if requested
        if display:
            # Resize for display if too large
            display_image = annotated
            max_display_size = 800
            h, w = display_image.shape[:2]
            if max(h, w) > max_display_size:
                scale = max_display_size / max(h, w)
                display_image = cv2.resize(display_image, None, fx=scale, fy=scale)
            
            cv2.imshow(f"YOLO Detection - {Path(model_path).stem}", display_image)
            key = cv2.waitKey(500)  # 500ms delay between images
            if key == 27:  # ESC to quit
                break
    
    if display:
        cv2.destroyAllWindows()
    
    # Calculate metrics
    avg_inference_time = total_inference_time / len(image_files) if image_files else 0
    
    metrics = {
        'model_path': model_path,
        'model_size_mb': engine.model_size_mb,
        'num_images': len(image_files),
        'total_detections': total_detections,
        'avg_detections_per_image': total_detections / len(image_files) if image_files else 0,
        'avg_inference_time_ms': avg_inference_time,
        'min_inference_time_ms': min(inference_times) if inference_times else 0,
        'max_inference_time_ms': max(inference_times) if inference_times else 0,
        'fps': 1000 / avg_inference_time if avg_inference_time > 0 else 0,
    }
    
    return metrics


def print_metrics_comparison(metrics_list: List[Dict[str, Any]], output_file: str = None):
    """Print a comparison table of metrics for multiple models."""
    lines = []
    
    lines.append("=" * 80)
    lines.append("MODEL COMPARISON METRICS")
    lines.append("=" * 80)
    
    # Header
    lines.append(f"\n{'Model':<40} {'Size (MB)':<12} {'Avg Time (ms)':<15} {'FPS':<10} {'Detections':<12}")
    lines.append("-" * 80)
    
    for metrics in metrics_list:
        model_name = Path(metrics['model_path']).stem
        lines.append(f"{model_name:<40} {metrics['model_size_mb']:<12.2f} {metrics['avg_inference_time_ms']:<15.2f} {metrics['fps']:<10.1f} {metrics['total_detections']:<12}")
    
    lines.append("-" * 80)
    
    # Size reduction comparison
    if len(metrics_list) >= 2:
        lines.append("\nSize Reduction Analysis:")
        fp32_models = [m for m in metrics_list if '_int8' not in m['model_path']]
        int8_models = [m for m in metrics_list if '_int8' in m['model_path']]
        
        for fp32 in fp32_models:
            base_name = Path(fp32['model_path']).stem
            for int8 in int8_models:
                if base_name in int8['model_path']:
                    reduction = (1 - int8['model_size_mb'] / fp32['model_size_mb']) * 100
                    speedup = fp32['avg_inference_time_ms'] / int8['avg_inference_time_ms'] if int8['avg_inference_time_ms'] > 0 else 0
                    lines.append(f"  {base_name}: {reduction:.1f}% size reduction, {speedup:.2f}x speedup")
    
    # Detailed metrics
    lines.append("\n" + "=" * 80)
    lines.append("DETAILED METRICS PER MODEL")
    lines.append("=" * 80)
    
    for metrics in metrics_list:
        model_name = Path(metrics['model_path']).stem
        lines.append(f"\n{model_name}:")
        lines.append(f"  Model Size: {metrics['model_size_mb']:.2f} MB")
        lines.append(f"  Images Tested: {metrics['num_images']}")
        lines.append(f"  Total Detections: {metrics['total_detections']}")
        lines.append(f"  Avg Detections/Image: {metrics['avg_detections_per_image']:.2f}")
        lines.append(f"  Avg Inference Time: {metrics['avg_inference_time_ms']:.2f} ms")
        lines.append(f"  Min Inference Time: {metrics['min_inference_time_ms']:.2f} ms")
        lines.append(f"  Max Inference Time: {metrics['max_inference_time_ms']:.2f} ms")
        lines.append(f"  FPS: {metrics['fps']:.1f}")
    
    # Print to console
    output_text = "\n".join(lines)
    print("\n" + output_text)
    
    # Save to file if path provided
    if output_file:
        with open(output_file, 'w') as f:
            f.write(output_text)
        print(f"\nResults saved to: {output_file}")


def main():
    """Main function to test quantized models."""
    base_dir = Path(__file__).parent
    image_folder = base_dir / "Sample_Images2"
    output_folder = base_dir / "output2"
    
    print("\n" + "="*60)
    print("YOLO Quantized Model Testing")
    print("="*60)
    
    # Define models to test
    models = [
        ("Yolov11n_320.onnx", 320),
        ("Yolov11n_320_int8.onnx", 320),
        ("Yolov11n_640.onnx", 640),
        ("Yolov11n_640_int8.onnx", 640),
    ]
    
    all_metrics = []
    
    for model_filename, input_size in models:
        model_path = base_dir / model_filename
        
        if not model_path.exists():
            print(f"\nWarning: Model not found: {model_path}")
            continue
        
        print(f"\n{'='*60}")
        print(f"Testing: {model_filename}")
        print(f"{'='*60}")
        
        # Create model-specific output folder
        model_output_folder = output_folder / Path(model_filename).stem
        
        metrics = test_model(
            str(model_path), 
            input_size, 
            str(image_folder),
            str(model_output_folder),
            display=True
        )
        
        all_metrics.append(metrics)
    
    # Print comparison and save to file
    if all_metrics:
        results_file = output_folder / "model_comparison_results.txt"
        print_metrics_comparison(all_metrics, str(results_file))
    
    print("\n" + "="*60)
    print("Testing Complete!")
    print("="*60)
    print(f"\nAnnotated images saved to: {output_folder}")


if __name__ == "__main__":
    main()

