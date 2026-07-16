
import cv2
import time
from ultralytics import YOLO

def main():
    print("Loading YOLO model...")
    model = YOLO("yolo11n.pt")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    print("Pipeline started successfully. Press 'q' to exit.")

    while True:
        start_time = time.time()
        
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame.")
            break

        # Running the object tracker
        results = model.track(
            source=frame, 
            persist=True, 
            tracker="bytetrack.yaml", 
            verbose=False
        )

        # Draw the tracking bounding boxes
        annotated_frame = results[0].plot()

        # Calculate latency
        latency = (time.time() - start_time) * 1000
        cv2.putText(
            annotated_frame, 
            f"Latency: {latency:.1f}ms", 
            (20, 40), 
            cv2.FONT_HERSHEY_SIMPLEX, 
            1, 
            (0, 255, 0), 
            2
        )

        cv2.imshow("Edge Analytics Prototype", annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()