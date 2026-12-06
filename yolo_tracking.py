from ultralytics import YOLO
import cv2
import math


# --------------------------------------------------
# LOAD YOLO MODEL
# --------------------------------------------------

print("Loading YOLO model...")

model = YOLO("yolo11n.pt")

print("YOLO model loaded successfully.")


# --------------------------------------------------
# VIDEO
# --------------------------------------------------

VIDEO_PATH = "test_videos/test.avi"

cap = cv2.VideoCapture(VIDEO_PATH)


if not cap.isOpened():

    print("ERROR: Could not open video")

    exit()


# --------------------------------------------------
# TRACKING LOOP
# --------------------------------------------------

while True:

    ret, frame = cap.read()


    if not ret:

        print("End of video.")

        break


    # --------------------------------------------------
    # YOLO TRACKING
    # --------------------------------------------------

    results = model.track(

        frame,

        persist=True,

        conf=0.4,

        verbose=False
    )


    result = results[0]


    # --------------------------------------------------
    # CHECK FOR TRACKED OBJECTS
    # --------------------------------------------------

    if result.boxes is not None:

        boxes = result.boxes


        for box in boxes:

            # Bounding box

            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()


            x1 = int(x1)
            y1 = int(y1)
            x2 = int(x2)
            y2 = int(y2)


            # --------------------------------------------------
            # OBJECT ID
            # --------------------------------------------------

            if box.id is not None:

                object_id = int(
                    box.id[0].cpu().numpy()
                )

            else:

                object_id = -1


            # --------------------------------------------------
            # CLASS
            # --------------------------------------------------

            class_id = int(
                box.cls[0].cpu().numpy()
            )


            class_name = model.names[class_id]


            # --------------------------------------------------
            # CONFIDENCE
            # --------------------------------------------------

            confidence = float(
                box.conf[0].cpu().numpy()
            )


            # --------------------------------------------------
            # CENTER
            # --------------------------------------------------

            center_x = int(
                (x1 + x2) / 2
            )

            center_y = int(
                (y1 + y2) / 2
            )


            # --------------------------------------------------
            # DRAW BOX
            # --------------------------------------------------

            cv2.rectangle(

                frame,

                (x1, y1),

                (x2, y2),

                (0, 255, 0),

                2
            )


            # --------------------------------------------------
            # DRAW CENTER
            # --------------------------------------------------

            cv2.circle(

                frame,

                (center_x, center_y),

                5,

                (0, 0, 255),

                -1
            )


            # --------------------------------------------------
            # LABEL
            # --------------------------------------------------

            label = (

                f"ID: {object_id} | "

                f"{class_name} | "

                f"{confidence:.2f}"
            )


            cv2.putText(

                frame,

                label,

                (x1, y1 - 10),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.5,

                (0, 255, 0),

                2
            )


    # --------------------------------------------------
    # DISPLAY
    # --------------------------------------------------

    cv2.imshow(

        "YOLO Object Tracking",

        frame
    )


    # Press Q

    if cv2.waitKey(1) & 0xFF == ord("q"):

        break


# --------------------------------------------------
# CLEANUP
# --------------------------------------------------

cap.release()

cv2.destroyAllWindows()

print("Tracking stopped.")