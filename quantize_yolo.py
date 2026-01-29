"""
YOLO Model ONNX Export and INT8 Static Quantization Script

This script converts YOLOv11n PyTorch models to ONNX format and applies
INT8 static quantization using sample images for calibration.
"""

import os
import glob
import numpy as np
import cv2
from pathlib import Path

import onnx
from onnxruntime.quantization import (
    quantize_static,
    CalibrationDataReader,
    QuantType,
    QuantFormat,
)
from ultralytics import YOLO


class YOLOCalibrationDataReader(CalibrationDataReader):
    """Calibration data reader for YOLO model quantization."""
    
    def __init__(self, calibration_image_folder: str, input_name: str, input_shape: tuple, max_images: int = 100):
        """
        Initialize the calibration data reader.
        
        Args:
            calibration_image_folder: Path to folder containing calibration images
            input_name: Name of the model's input tensor
            input_shape: Expected input shape (batch, channels, height, width)
            max_images: Maximum number of images to use for calibration
        """
        self.input_name = input_name
        self.input_shape = input_shape
        self.image_size = (input_shape[3], input_shape[2])  # (width, height)
        
        # Get list of image files
        image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp']
        self.image_files = []
        for ext in image_extensions:
            self.image_files.extend(glob.glob(os.path.join(calibration_image_folder, ext)))
        
        # Limit number of images
        self.image_files = self.image_files[:max_images]
        self.current_index = 0
        
        print(f"Found {len(self.image_files)} images for calibration")
    
    def get_next(self):
        """Get the next calibration data sample."""
        if self.current_index >= len(self.image_files):
            return None
        
        image_path = self.image_files[self.current_index]
        self.current_index += 1
        
        # Load and preprocess image
        image = cv2.imread(image_path)
        if image is None:
            return self.get_next()  # Skip invalid images
        
        # Preprocess for YOLO
        input_data = self._preprocess_image(image)
        
        return {self.input_name: input_data}
    
    def _preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocess image for YOLO model input.
        
        Args:
            image: Input image in BGR format
            
        Returns:
            Preprocessed image tensor
        """
        # Resize to model input size
        image = cv2.resize(image, self.image_size)
        
        # Convert BGR to RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Normalize to [0, 1]
        image = image.astype(np.float32) / 255.0
        
        # Transpose from HWC to CHW format
        image = np.transpose(image, (2, 0, 1))
        
        # Add batch dimension
        image = np.expand_dims(image, axis=0)
        
        return image
    
    def rewind(self):
        """Reset the data reader to the beginning."""
        self.current_index = 0


def export_to_onnx(pt_model_path: str, onnx_output_path: str, input_size: int):
    """
    Export PyTorch YOLO model to ONNX format.
    
    Args:
        pt_model_path: Path to the PyTorch model file
        onnx_output_path: Path for the output ONNX model
        input_size: Input image size (assumes square input)
    """
    print(f"\n{'='*60}")
    print(f"Exporting {pt_model_path} to ONNX format...")
    print(f"{'='*60}")
    
    # Load YOLO model
    model = YOLO(pt_model_path)
    
    # Export to ONNX
    model.export(
        format='onnx',
        imgsz=input_size,
        dynamic=False,
        simplify=True,
        opset=17,
    )
    
    # Ultralytics exports to same directory with .onnx extension
    exported_path = pt_model_path.replace('.pt', '.onnx')
    
    # Move to desired output path if different
    if exported_path != onnx_output_path:
        import shutil
        shutil.move(exported_path, onnx_output_path)
    
    print(f"ONNX model saved to: {onnx_output_path}")
    
    # Get model size
    model_size = os.path.getsize(onnx_output_path) / (1024 * 1024)
    print(f"Model size: {model_size:.2f} MB")
    
    return onnx_output_path


def quantize_model(onnx_model_path: str, quantized_output_path: str, 
                   calibration_folder: str, input_size: int):
    """
    Apply INT8 static quantization to ONNX model.
    
    Args:
        onnx_model_path: Path to the FP32 ONNX model
        quantized_output_path: Path for the quantized output model
        calibration_folder: Path to folder containing calibration images
        input_size: Input image size
    """
    print(f"\n{'='*60}")
    print(f"Quantizing {onnx_model_path}...")
    print(f"{'='*60}")
    
    # Load model to get input name and identify nodes to skip
    model = onnx.load(onnx_model_path)
    input_name = model.graph.input[0].name
    print(f"Model input name: {input_name}")
    
    # Get all node names to identify output layers to skip quantization
    # Skip the last few layers (detection head) to preserve accuracy
    nodes_to_exclude = []
    all_nodes = [node.name for node in model.graph.node]
    
    # Find Conv and other compute nodes near the output to exclude
    # Typically the last detection layers should stay in FP32 for better accuracy
    output_node_names = [output.name for output in model.graph.output]
    
    # Find nodes that produce outputs and their predecessors (last ~10 nodes)
    if len(all_nodes) > 10:
        # Exclude the last several nodes which are typically the detection head
        nodes_to_exclude = all_nodes[-15:]  # Exclude last 15 nodes
        print(f"Excluding {len(nodes_to_exclude)} output nodes from quantization for accuracy")
    
    # Create calibration data reader
    input_shape = (1, 3, input_size, input_size)
    calibration_reader = YOLOCalibrationDataReader(
        calibration_image_folder=calibration_folder,
        input_name=input_name,
        input_shape=input_shape,
        max_images=50  # Use 50 images for calibration
    )
    
    # Perform static quantization with nodes excluded
    print("Running static quantization with calibration data...")
    quantize_static(
        model_input=onnx_model_path,
        model_output=quantized_output_path,
        calibration_data_reader=calibration_reader,
        quant_format=QuantFormat.QDQ,
        per_channel=True,
        weight_type=QuantType.QInt8,
        activation_type=QuantType.QUInt8,
        nodes_to_exclude=nodes_to_exclude,
    )
    
    print(f"Quantized model saved to: {quantized_output_path}")
    
    # Compare model sizes
    original_size = os.path.getsize(onnx_model_path) / (1024 * 1024)
    quantized_size = os.path.getsize(quantized_output_path) / (1024 * 1024)
    reduction = (1 - quantized_size / original_size) * 100
    
    print(f"\nModel Size Comparison:")
    print(f"  Original (FP32): {original_size:.2f} MB")
    print(f"  Quantized (INT8): {quantized_size:.2f} MB")
    print(f"  Size Reduction: {reduction:.1f}%")
    
    return quantized_output_path


def main():
    """Main function to run the quantization pipeline."""
    # Define paths
    base_dir = Path(__file__).parent
    calibration_folder = base_dir / "Calibration_Images"
    
    # Model configurations: (pt_path, input_size)
    models = [
        ("Yolov11n_320.pt", 320),
        ("Yolov11n_640.pt", 640),
    ]
    
    print("\n" + "="*60)
    print("YOLO Model ONNX Export and INT8 Quantization")
    print("="*60)
    
    for pt_filename, input_size in models:
        pt_path = base_dir / pt_filename
        
        if not pt_path.exists():
            print(f"\nWarning: Model not found: {pt_path}")
            continue
        
        # Define output paths
        onnx_path = str(pt_path).replace('.pt', '.onnx')
        quantized_path = str(pt_path).replace('.pt', '_int8.onnx')
        
        # Step 1: Export to ONNX
        export_to_onnx(str(pt_path), onnx_path, input_size)
        
        # Step 2: Quantize
        quantize_model(onnx_path, quantized_path, str(calibration_folder), input_size)
    
    print("\n" + "="*60)
    print("Quantization Complete!")
    print("="*60)
    print("\nGenerated files:")
    for pt_filename, _ in models:
        base_name = pt_filename.replace('.pt', '')
        print(f"  - {base_name}.onnx (FP32)")
        print(f"  - {base_name}_int8.onnx (INT8 Quantized)")


if __name__ == "__main__":
    main()

