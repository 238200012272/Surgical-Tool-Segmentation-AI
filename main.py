# Project: Real-Time Instance Segmentation for Surgical Tools
# Course: Artificial Intelligence and Applications - Assignment 2
# Student: Ali Rabie Hussein
# University: Al-Farabi University
# Technique: YOLOv8-seg (Instance Segmentation)

import cv2
from ultralytics import YOLO

def main():
    # 1. Load the pre-trained YOLOv8 segmentation model
    # We use the 'nano' version for real-time performance on laptop GPUs
    try:
        model = YOLO('yolov8n-seg.pt') 
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    # 2. Initialize video capture (0 for webcam or provide video file path)
    # This addresses the 'Real-Time' requirement of the assignment
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open video source.")
        return

    print("Starting real-time segmentation... Press 'q' to exit.")

    while True:
        # 3. Capture frame-by-frame
        success, frame = cap.read()
        if not success:
            break

        # 4. Perform Inference (Ablation parameter: conf threshold)
        # We set conf=0.4 as determined in our ablation experiment for optimal balance
        results = model.predict(source=frame, conf=0.4, save=False, verbose=False)
        
        # 5. Visualize the results
        # .plot() draws bounding boxes, labels, and pixel-level masks
        annotated_frame = results[0].plot()
        
        # 6. Display the resulting frame
        cv2.imshow("AI Surgical Tool Instance Segmentation - Ali Rabie", annotated_frame)

        # 7. Exit condition
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    # 8. Cleanup
    cap.release()
    cv2.destroyAllWindows()
    print("Process completed.")

if __name__ == "__main__":
    main()
