from ultralytics import YOLO
import cv2

# Load your trained model
model = YOLO("runs/detect/train7/weights/best.pt")

# Input video
source = "D:/fire smoke detector/fs2.mp4"

# Open video
cap = cv2.VideoCapture(source)

# Save processed video
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter("output_with_labels.mp4", fourcc, int(cap.get(5)),
                      (int(cap.get(3)), int(cap.get(4))))

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Run YOLO detection on frame
    results = model(frame, conf=0.5)
    r = results[0]

    # Draw YOLO’s bounding boxes + labels
    annotated = r.plot()

    # Show live video with boxes
    cv2.imshow("Fire & Smoke Detection", annotated)

    # Save frame to output video
    out.write(annotated)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
out.release()
cv2.destroyAllWindows()
print("✅ Video finished. Saved as output_with_labels.mp4")