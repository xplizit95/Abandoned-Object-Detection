from ultralytics import YOLO
import cv2
import math

VIDEO_PATH = "test_videos/video5.avi"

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
        classes=[0, 26],       # Person + Handbag
        tracker="bytetrack.yaml",
        verbose=False
    )

    result = results[0]

    persons = []
    handbags = []

    # -----------------------------------------
    # COLLECT DETECTIONS
    # -----------------------------------------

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

            class_id = int(
                box.cls[0].cpu().numpy()
            )

            if box.id is not None:
                object_id = int(
                    box.id[0].cpu().numpy()
                )
            else:
                object_id = -1

            center_x = int((x1 + x2) / 2)
            center_y = int((y1 + y2) / 2)

            center = (center_x, center_y)

            # PERSON
            if class_id == 0:

                persons.append({
                    "id": object_id,
                    "center": center,
                    "box": (x1, y1, x2, y2)
                })

            # HANDBAG
            elif class_id == 26:

                handbags.append({
                    "id": object_id,
                    "center": center,
                    "box": (x1, y1, x2, y2),
                    "confidence": confidence
                })

    # -----------------------------------------
    # DRAW PERSONS
    # -----------------------------------------

    for person in persons:

        x1, y1, x2, y2 = person["box"]

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (255, 0, 0),
            2
        )

        cv2.circle(
            frame,
            person["center"],
            5,
            (255, 0, 0),
            -1
        )

        cv2.putText(
            frame,
            f"PERSON ID: {person['id']}",
            (x1, max(25, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 0, 0),
            2
        )

    # -----------------------------------------
    # DRAW HANDBAGS + DISTANCE
    # -----------------------------------------

    for bag in handbags:

        x1, y1, x2, y2 = bag["box"]

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 255),
            3
        )

        cv2.circle(
            frame,
            bag["center"],
            5,
            (0, 0, 255),
            -1
        )

        nearest_distance = None

        # Find nearest person
        for person in persons:

            distance = math.sqrt(

                (bag["center"][0] - person["center"][0]) ** 2
                +
                (bag["center"][1] - person["center"][1]) ** 2

            )

            if (
                nearest_distance is None
                or distance < nearest_distance
            ):
                nearest_distance = distance

        # Bag information
        cv2.putText(
            frame,
            f"HANDBAG ID: {bag['id']}",
            (x1, max(25, y1 - 35)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"Confidence: {bag['confidence']:.2f}",
            (x1, max(45, y1 - 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            2
        )

        if nearest_distance is not None:

            cv2.putText(
                frame,
                f"Person distance: {nearest_distance:.0f}px",
                (x1, y2 + 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            # Draw line between person and bag
            nearest_person = min(
                persons,
                key=lambda p: math.sqrt(
                    (bag["center"][0] - p["center"][0]) ** 2
                    +
                    (bag["center"][1] - p["center"][1]) ** 2
                )
            )

            cv2.line(
                frame,
                bag["center"],
                nearest_person["center"],
                (255, 255, 255),
                2
            )

    # -----------------------------------------
    # DISPLAY
    # -----------------------------------------

    cv2.putText(
        frame,
        "PERSON + HANDBAG RELATIONSHIP TEST",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    cv2.imshow(
        "Person Bag Test",
        frame
    )

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


cap.release()
cv2.destroyAllWindows()

print("Test stopped.")