# -*- coding: utf-8 -*-
import onnxruntime as ort
import os
import cv2
import numpy as np
from collections import Counter
import glob

from PIL import Image



# ------------Change Here------
DETECTION_MODEL_PATH = r".\Yolov11n_320_int8.onnx"
INFERENCE_CONF = 0.7
IOU_THRESHOLD = 0.45  # IoU threshold for NMS
SAMPLE_IMAGE_DIR_PATH = r".\Sample_Images"
OUTPUT_DIR = r".\Output"
# ------------------------------



class ImgProcessing:

    # init method or constructor
    def __init__(self):
       
        
        # Custom classes for warehouse detection
        self.class_names = ["Pedestrian", "AGV", "PalletJet", "Trolley"]

        # Use image count as image name
        self.imgCount = 0

        # Load model directly from path
        print(f"Loading model: {DETECTION_MODEL_PATH}")
        self.model = ort.InferenceSession(DETECTION_MODEL_PATH) 
        self.input_name = self.model.get_inputs()[0].name

        input_info = self.model.get_inputs()[0]
        print("Name:", input_info.name)
        print("Shape:", input_info.shape)
        print("Type:", input_info.type)
        self.input_height, self.input_width = input_info.shape[2], input_info.shape[3]




    def onnx_preprocess(self, image):
        """Load and preprocess image for ONNX YOLO inference"""
        
        # Resize to model input size
        resized = cv2.resize(image, (self.input_width, self.input_height))
        
        # Convert BGR to RGB
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        
        # Normalize to [0, 1]
        normalized = rgb.astype(np.float32) / 255.0
        
        # Transpose from HWC to CHW format
        transposed = np.transpose(normalized, (2, 0, 1))
        
        # Add batch dimension: (3, H, W) -> (1, 3, H, W)
        img_tensor = np.expand_dims(transposed, axis=0)
        
        return img_tensor
    
    def nms(self, boxes, scores, iou_threshold):
        """
        Apply Non-Maximum Suppression to filter overlapping boxes.
        
        Args:
            boxes: List of boxes in (x, y, w, h) format
            scores: List of confidence scores
            iou_threshold: IoU threshold for suppression
            
        Returns:
            List of indices to keep
        """
        if len(boxes) == 0:
            return []
        
        boxes = np.array(boxes)
        scores = np.array(scores)
        
        # Convert (x, y, w, h) to (x1, y1, x2, y2)
        x1 = boxes[:, 0]
        y1 = boxes[:, 1]
        x2 = boxes[:, 0] + boxes[:, 2]
        y2 = boxes[:, 1] + boxes[:, 3]
        
        areas = (x2 - x1) * (y2 - y1)
        order = scores.argsort()[::-1]
        
        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)
            
            if order.size == 1:
                break
            
            # Calculate IoU with remaining boxes
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            
            w = np.maximum(0, xx2 - xx1)
            h = np.maximum(0, yy2 - yy1)
            intersection = w * h
            
            iou = intersection / (areas[i] + areas[order[1:]] - intersection + 1e-6)
            
            # Keep boxes with IoU below threshold
            mask = iou <= iou_threshold
            order = order[1:][mask]
        
        return keep
    
    

    

        


#-----------------------------Below is replacable image processing code------------------------------------
    
   

    
    # image processing definition
    # image: numpy image (Can be processed by Opencv)
    def processAnImg(self, image):
            
            # Preprocess the image
            image = self.onnx_preprocess(image)

            # Perform inference
            # A standard YOLOv8 or YOLOv11 ONNX model typically outputs a tensor with the shape: 
            # [batch_size, 4 + num_classes, num_predictions] (e.g., [1, 84, 8400])
            outputs = self.model.run(None, {self.input_name: image})

            # Parse detections
            # outputs[0] gets you the array: (1, 84, 8400)
            # outputs[0][0] gets you the actual data: (84, 8400)
            output = outputs[0][0]
            
            # Transpose (84, 8400) -> (8400, 84)
            output = output.T 

            # Collect all detections before NMS
            all_boxes = []
            all_scores = []
            all_class_ids = []
            
            for detection in output:
                if len(detection) > 4:
                    x_center, y_center, width, height = detection[:4]
                    class_scores = detection[4:]
                    
                    # Only consider detections with confidence above threshold
                    max_score = np.max(class_scores)
                    if max_score > INFERENCE_CONF:
                        class_id = np.argmax(class_scores)
                        
                        x1 = int(x_center - width / 2)
                        y1 = int(y_center - height / 2)
                        w, h = int(width), int(height)
                        
                        all_boxes.append((x1, y1, w, h))
                        all_scores.append(max_score)
                        all_class_ids.append(class_id)
            
            # Apply NMS to filter overlapping boxes
            keep_indices = self.nms(all_boxes, all_scores, IOU_THRESHOLD)
            
            # Filter results using NMS indices
            box_list = []
            detected_names_list = []
            
            for idx in keep_indices:
                box = all_boxes[idx]
                class_id = all_class_ids[idx]
                score = all_scores[idx]
                
                box_list.append(box)
                detected_names_list.append(self.class_names[int(class_id)])
                
                print(f"Detected {self.class_names[int(class_id)]} with confidence {score:.2f} at [{box[0]}, {box[1]}, {box[2]}, {box[3]}]")
            
            # Get detected item count for each class
            class_counts_dict = Counter(detected_names_list)
            
            # Get an ordered list of detected object names and their boxes
            name_box_list = list(zip(detected_names_list, box_list))

            # Print the count for each class
            class_count_list = []
            for class_name, count in class_counts_dict.items():
                class_count_list.append((class_name, count))
           
            return class_count_list, name_box_list



def draw_bounding_boxes(image, name_box_list, orig_width, orig_height, input_width, input_height):
    """Draw bounding boxes on the image with class labels"""
    
    # Generate colors for each class
    np.random.seed(42)
    colors = [(102, 255, 102), (255, 178, 102), (102, 178, 255), (255, 102, 178)]  # Green, Orange, Blue, Pink
    class_names = ["Pedestrian", "AGV", "PalletJet", "Trolley"]
    
    # Scale factors to convert from model input size to original image size
    scale_x = orig_width / input_width
    scale_y = orig_height / input_height
    
    for class_name, box in name_box_list:
        x, y, w, h = box
        
        # Scale coordinates to original image size
        x1 = int(x * scale_x)
        y1 = int(y * scale_y)
        x2 = int((x + w) * scale_x)
        y2 = int((y + h) * scale_y)
        
        # Clip to image bounds
        x1 = max(0, min(x1, orig_width))
        y1 = max(0, min(y1, orig_height))
        x2 = max(0, min(x2, orig_width))
        y2 = max(0, min(y2, orig_height))
        
        # Get color for this class
        class_idx = class_names.index(class_name) if class_name in class_names else 0
        color = colors[class_idx % len(colors)]
        
        # Draw bounding box
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        
        # Draw label background
        label = class_name
        (label_width, label_height), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
        )
        cv2.rectangle(
            image, 
            (x1, y1 - label_height - baseline - 5), 
            (x1 + label_width + 5, y1), 
            color, 
            -1
        )
        
        # Draw label text
        cv2.putText(
            image, label, (x1 + 2, y1 - baseline - 2),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2
        )
    
    return image


if __name__ == "__main__":    

    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    folder = SAMPLE_IMAGE_DIR_PATH
    extensions = ("*.png", "*.jpg", "*.jpeg")

    # Collect paths (flat folder; not subfolders)
    image_paths = []
    for ext in extensions:
        image_paths.extend(glob.glob(os.path.join(folder, ext)))

    # Optional: sort for stable order
    image_paths.sort()
    
    # Limit to first 20 images for testing
    image_paths = image_paths[:20]

    print(f"\nProcessing {len(image_paths)} images from: {folder}")
    print(f"Using model: {DETECTION_MODEL_PATH}")
    print(f"Output directory: {OUTPUT_DIR}\n")

    # Create processor once (loads model)
    imgProcessingObj = ImgProcessing()

    # Read images from the specified folder
    for i, image_path in enumerate(image_paths):
        print(f"\n[{i+1}/{len(image_paths)}] Processing: {os.path.basename(image_path)}")
        
        oriImg = cv2.imread(image_path)
        if oriImg is None:
            print(f"  Warning: Could not load image")
            continue
            
        oriImg_height, oriImg_width = oriImg.shape[:2]
        
        # Process the image
        class_count_list, name_box_list = imgProcessingObj.processAnImg(oriImg)
        
        print(f"  Detections: {len(name_box_list)}")
        for class_name, count in class_count_list:
            print(f"    - {class_name}: {count}")

        # Draw bounding boxes
        annotated_img = draw_bounding_boxes(
            oriImg, name_box_list, 
            oriImg_width, oriImg_height,
            imgProcessingObj.input_width, imgProcessingObj.input_height
        )
        
        # Save output image
        output_path = os.path.join(OUTPUT_DIR, f"detected_{os.path.basename(image_path)}")
        cv2.imwrite(output_path, annotated_img)

    print(f"\n{'='*60}")
    print(f"Processing Complete!")
    print(f"Output images saved to: {OUTPUT_DIR}")
    print(f"{'='*60}")
