from ultralytics import YOLO
import cv2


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
# PROCESS VIDEO
# --------------------------------------------------

while True:

    ret, frame = cap.read()


    if not ret:

        print("End of video.")

        break


    # --------------------------------------------------
    # YOLO DETECTION
    # --------------------------------------------------

    results = model(

        frame,

        conf=0.4,

        verbose=False
    )


    # --------------------------------------------------
    # DRAW DETECTIONS
    # --------------------------------------------------

    annotated_frame = results[0].plot()


    # --------------------------------------------------
    # DISPLAY
    # --------------------------------------------------

    cv2.imshow(

        "YOLO Object Detection",

        annotated_frame
    )


    # Press Q to quit

    if cv2.waitKey(1) & 0xFF == ord("q"):

        break


# --------------------------------------------------
# CLEANUP
# --------------------------------------------------

cap.release()

cv2.destroyAllWindows()

print("YOLO detection stopped.")