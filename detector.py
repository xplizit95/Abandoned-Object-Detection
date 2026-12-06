import cv2
import math
import time

VIDEO_PATH = "test_videos/video5.avi"

# Detection settings
MIN_CONTOUR_AREA = 1200
MAX_CONTOUR_AREA = 50000

MOVEMENT_THRESHOLD = 15
MATCH_DISTANCE = 80

STATIONARY_TIME_THRESHOLD = 5

# Ignore very thin objects
MIN_WIDTH = 20
MIN_HEIGHT = 20


cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print("ERROR: Could not open video")
    exit()


fps = cap.get(cv2.CAP_PROP_FPS)

print("Video FPS:", fps)


# --------------------------------------------------
# CAPTURE BACKGROUND
# --------------------------------------------------

ret, background_frame = cap.read()

if not ret:
    print("ERROR: Could not read background frame")
    cap.release()
    exit()


background_gray = cv2.cvtColor(
    background_frame,
    cv2.COLOR_BGR2GRAY
)

print("Background frame captured.")


# --------------------------------------------------
# OBJECT STORAGE
# --------------------------------------------------

objects = {}

next_object_id = 1


# --------------------------------------------------
# MAIN LOOP
# --------------------------------------------------

while True:

    ret, frame = cap.read()

    if not ret:
        print("End of video.")
        break


    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )


    # --------------------------------------------------
    # BACKGROUND DIFFERENCE
    # --------------------------------------------------

    difference = cv2.absdiff(
        background_gray,
        gray
    )


    _, threshold = cv2.threshold(
        difference,
        40,
        255,
        cv2.THRESH_BINARY
    )


    # --------------------------------------------------
    # REMOVE NOISE
    # --------------------------------------------------

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (7, 7)
    )


    threshold = cv2.morphologyEx(
        threshold,
        cv2.MORPH_OPEN,
        kernel
    )


    threshold = cv2.morphologyEx(
        threshold,
        cv2.MORPH_CLOSE,
        kernel
    )


    # --------------------------------------------------
    # FIND CONTOURS
    # --------------------------------------------------

    contours, _ = cv2.findContours(
        threshold,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )


    detected_objects = []


    for contour in contours:

        area = cv2.contourArea(contour)


        # Ignore small random areas

        if area < MIN_CONTOUR_AREA:
            continue


        # Ignore extremely large areas

        if area > MAX_CONTOUR_AREA:
            continue


        x, y, w, h = cv2.boundingRect(contour)


        # Ignore very small boxes

        if w < MIN_WIDTH or h < MIN_HEIGHT:
            continue


        # Ignore very thin shapes

        aspect_ratio = w / float(h)

        if aspect_ratio > 5 or aspect_ratio < 0.2:
            continue


        center = (
            x + w // 2,
            y + h // 2
        )


        detected_objects.append({

            "center": center,

            "bbox": (x, y, w, h),

            "area": area
        })


    # --------------------------------------------------
    # MATCH OBJECTS
    # --------------------------------------------------

    matched_ids = set()


    for detection in detected_objects:

        current_center = detection["center"]

        best_id = None

        best_distance = float("inf")


        for object_id, obj in objects.items():

            if object_id in matched_ids:
                continue


            previous_center = obj["center"]


            distance = math.sqrt(

                (current_center[0] -
                 previous_center[0]) ** 2

                +

                (current_center[1] -
                 previous_center[1]) ** 2
            )


            if distance < best_distance:

                best_distance = distance

                best_id = object_id


        # --------------------------------------------------
        # EXISTING OBJECT
        # --------------------------------------------------

        if (
            best_id is not None
            and best_distance < MATCH_DISTANCE
        ):

            object_id = best_id

            obj = objects[object_id]


            if best_distance <= MOVEMENT_THRESHOLD:

                if obj["stationary_start"] is None:

                    obj["stationary_start"] = time.time()

                obj["status"] = "STATIONARY"


            else:

                obj["stationary_start"] = None

                obj["status"] = "MOVING"

                obj["abandoned"] = False


            obj["center"] = current_center

            obj["bbox"] = detection["bbox"]

            obj["last_seen"] = time.time()

            matched_ids.add(object_id)


        # --------------------------------------------------
        # NEW OBJECT
        # --------------------------------------------------

        else:

            object_id = next_object_id

            next_object_id += 1


            objects[object_id] = {

                "center": current_center,

                "bbox": detection["bbox"],

                "stationary_start": None,

                "status": "MOVING",

                "abandoned": False,

                "last_seen": time.time(),

                "frames_seen": 1
            }


            matched_ids.add(object_id)


    # --------------------------------------------------
    # REMOVE OLD OBJECTS
    # --------------------------------------------------

    current_time = time.time()


    objects_to_remove = []


    for object_id, obj in objects.items():

        if current_time - obj["last_seen"] > 2:

            objects_to_remove.append(object_id)


    for object_id in objects_to_remove:

        del objects[object_id]


    # --------------------------------------------------
    # DRAW OBJECTS
    # --------------------------------------------------

    for object_id, obj in objects.items():

        x, y, w, h = obj["bbox"]

        center = obj["center"]


        stationary_time = 0


        if obj["stationary_start"] is not None:

            stationary_time = (
                time.time()
                - obj["stationary_start"]
            )


        # --------------------------------------------------
        # ABANDONED CHECK
        # --------------------------------------------------

        if stationary_time >= STATIONARY_TIME_THRESHOLD:

            obj["abandoned"] = True


        # --------------------------------------------------
        # STATUS
        # --------------------------------------------------

        if obj["abandoned"]:

            color = (0, 0, 255)

            status = "ABANDONED"


        elif obj["status"] == "STATIONARY":

            color = (0, 255, 255)

            status = "STATIONARY"


        else:

            color = (0, 255, 0)

            status = "MOVING"


        # --------------------------------------------------
        # DRAW
        # --------------------------------------------------

        cv2.rectangle(

            frame,

            (x, y),

            (x + w, y + h),

            color,

            2
        )


        cv2.circle(

            frame,

            center,

            5,

            (255, 0, 0),

            -1
        )


        cv2.putText(

            frame,

            f"ID: {object_id}",

            (x, y - 35),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.55,

            color,

            2
        )


        cv2.putText(

            frame,

            f"{status}",

            (x, y - 15),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.55,

            color,

            2
        )


        cv2.putText(

            frame,

            f"Stationary: {stationary_time:.1f}s",

            (x, y + h + 20),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.5,

            color,

            2
        )


        # --------------------------------------------------
        # ABANDONED ALERT
        # --------------------------------------------------

        if obj["abandoned"]:

            cv2.putText(

                frame,

                "ABANDONED OBJECT",

                (x, y + h + 45),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.65,

                (0, 0, 255),

                2
            )


    # --------------------------------------------------
    # GLOBAL ALERT
    # --------------------------------------------------

    abandoned_found = any(

        obj["abandoned"]

        for obj in objects.values()
    )


    if abandoned_found:

        cv2.rectangle(

            frame,

            (0, 0),

            (frame.shape[1], 70),

            (0, 0, 255),

            -1
        )


        cv2.putText(

            frame,

            "!!! ABANDONED OBJECT DETECTED !!!",

            (20, 45),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.9,

            (255, 255, 255),

            2
        )


    # --------------------------------------------------
    # DISPLAY
    # --------------------------------------------------

    cv2.imshow(

        "Abandoned Object Detection",

        frame
    )


    cv2.imshow(

        "Processed Mask",

        threshold
    )


    delay = max(1, int(1000 / fps))


    if cv2.waitKey(delay) & 0xFF == ord("q"):

        break


# --------------------------------------------------
# CLEANUP
# --------------------------------------------------

cap.release()

cv2.destroyAllWindows()

print("Detection stopped.")