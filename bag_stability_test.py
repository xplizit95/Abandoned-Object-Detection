from ultralytics import YOLO
import cv2

VIDEO_PATH = "test_videos/test.avi"

model = YOLO("yolo11n.pt")

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print("ERROR: Could not open video")
    exit()

while True:

    ret, frame = cap.read()

    if not ret:
        print("End of video.")
        break

    results = model.track(
        frame,
        persist=True,
        conf=0.05,
        classes=[26],
        tracker="bytetrack.yaml",
        verbose=False
    )

    result = results[0]

    if result.boxes is not None:

        for box in result.boxes:

            x1, y1, x2, y2 = (
                box.xyxy[0]
                .cpu()
                .numpy()
                .astype(int)
            )

            confidence = float(
                box.conf[0].cpu().numpy()
            )

            if box.id is not None:
                object_id = int(
                    box.id[0].cpu().numpy()
                )
            else:
                object_id = -1

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 255),
                3
            )

            cv2.putText(
                frame,
                f"Handbag ID: {object_id}",
                (x1, max(25, y1 - 30)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2
            )

            cv2.putText(
                frame,
                f"Confidence: {confidence:.3f}",
                (x1, max(45, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2
            )

            print(
                f"Handbag detected | "
                f"ID: {object_id} | "
                f"Confidence: {confidence:.3f}"
            )

    cv2.imshow(
        "Bag Stability Test",
        frame
    )

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

print("Test stopped.")