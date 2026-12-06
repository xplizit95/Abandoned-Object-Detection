from ultralytics import YOLO
import cv2

VIDEO_PATH = "test_videos/test.avi"

model = YOLO("yolo11n.pt")

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print("ERROR: Could not open video")
    exit()

print("\nStarting YOLO detection...\n")

while True:

    ret, frame = cap.read()

    if not ret:
        print("End of video.")
        break

    results = model(
        frame,
        conf=0.15,
        verbose=False
    )

    result = results[0]

    if result.boxes is not None:

        for box in result.boxes:

            class_id = int(box.cls[0].cpu().numpy())

            class_name = model.names[class_id]

            confidence = float(
                box.conf[0].cpu().numpy()
            )

            x1, y1, x2, y2 = (
                box.xyxy[0]
                .cpu()
                .numpy()
                .astype(int)
            )

            print(
                f"Detected: {class_name:15s} "
                f"Confidence: {confidence:.2f}"
            )

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            label = f"{class_name} {confidence:.2f}"

            cv2.putText(
                frame,
                label,
                (x1, max(20, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

    cv2.imshow(
        "YOLO Bag Detection Test",
        frame
    )

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()