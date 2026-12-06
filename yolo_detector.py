from ultralytics import YOLO
import cv2
import math
import time
import os
import csv
import sys

# =========================================================
# CONFIGURATION
# =========================================================

if len(sys.argv) > 1:
    VIDEO_PATH = sys.argv[1]
else:
    VIDEO_PATH = "test_videos/test.avi"
MODEL_PATH = "yolo11n.pt"

CONFIDENCE = 0.05

MOVEMENT_THRESHOLD = 15

STATIONARY_TIME_THRESHOLD = 5

PERSON_AWAY_DISTANCE = 180

PERSON_AWAY_TIME = 3

OUTPUT_FOLDER = "outputs"

LOG_FILE = os.path.join(
    OUTPUT_FOLDER,
    "abandoned_events.csv"
)

if not os.path.exists(LOG_FILE):

    with open(
        LOG_FILE,
        "w",
        newline=""
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "Timestamp",
            "Object_ID",
            "Confidence",
            "Stationary_Time",
            "Event"
        ])

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

alert_saved = False


# =========================================================
# LOAD MODEL
# =========================================================

print("Loading YOLO model...")

model = YOLO(MODEL_PATH)

print("YOLO model loaded successfully.")


# =========================================================
# OPEN VIDEO
# =========================================================

cap = cv2.VideoCapture(VIDEO_PATH)
output_path = "outputs/processed_output.mp4"

os.makedirs("outputs", exist_ok=True)

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)

if fps <= 0:
    fps = 25

fourcc = cv2.VideoWriter_fourcc(*"XVID")

output_path = "outputs/processed_output.avi"

out = cv2.VideoWriter(
    output_path,
    fourcc,
    fps,
    (width, height)
)

if not out.isOpened():
    print("ERROR: Could not create output video.")
    cap.release()
    exit()

print("Output video:", output_path)

if not cap.isOpened():

    print("ERROR: Could not open video")

    exit()


# =========================================================
# OBJECT MEMORY
# =========================================================

bag_history = {}


# =========================================================
# MAIN LOOP
# =========================================================

while True:

    ret, frame = cap.read()

    if not ret:

        print("End of video.")

        break


    # =====================================================
    # YOLO TRACKING
    # =====================================================

    results = model.track(

        frame,

        persist=True,

        conf=CONFIDENCE,

        classes=[0, 26],

        tracker="bytetrack.yaml",

        verbose=False
    )


    result = results[0]


    persons = []

    handbags = []


    # =====================================================
    # READ DETECTIONS
    # =====================================================

    if result.boxes is not None:

        for box in result.boxes:

            x1, y1, x2, y2 = (

                box.xyxy[0]

                .cpu()

                .numpy()

                .astype(int)
            )


            confidence = float(

                box.conf[0]

                .cpu()

                .numpy()
            )


            class_id = int(

                box.cls[0]

                .cpu()

                .numpy()
            )


            if box.id is not None:

                object_id = int(

                    box.id[0]

                    .cpu()

                    .numpy()
                )

            else:

                object_id = -1


            center_x = int(

                (x1 + x2) / 2
            )


            center_y = int(

                (y1 + y2) / 2
            )


            center = (

                center_x,

                center_y
            )


            # =================================================
            # PERSON
            # =================================================

            if class_id == 0:

                persons.append({

                    "id": object_id,

                    "center": center,

                    "box": (

                        x1,

                        y1,

                        x2,

                        y2
                    )
                })


            # =================================================
            # HANDBAG
            # =================================================

            elif class_id == 26:

                handbags.append({

                    "id": object_id,

                    "center": center,

                    "box": (

                        x1,

                        y1,

                        x2,

                        y2
                    ),

                    "confidence": confidence
                })


    # =====================================================
    # DRAW PERSONS
    # =====================================================

    for person in persons:

        x1, y1, x2, y2 = person["box"]

        center = person["center"]


        cv2.rectangle(

            frame,

            (x1, y1),

            (x2, y2),

            (255, 0, 0),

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

            f"PERSON ID: {person['id']}",

            (x1, max(25, y1 - 10)),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.6,

            (255, 0, 0),

            2
        )


    # =====================================================
    # PROCESS HANDBAGS
    # =====================================================

    for bag in handbags:

        bag_id = bag["id"]

        x1, y1, x2, y2 = bag["box"]

        center = bag["center"]

        confidence = bag["confidence"]


        # -------------------------------------------------
        # INITIALIZE BAG
        # -------------------------------------------------

        if bag_id not in bag_history:

            bag_history[bag_id] = {

                "previous_center": center,

                "stationary_start": None,

                "stationary_time": 0,

                "near_person": False,

                "away_start": None,

                "abandoned": False
            }


        data = bag_history[bag_id]


        # =================================================
        # MOVEMENT CALCULATION
        # =================================================

        previous_center = data["previous_center"]


        movement = math.sqrt(

            (center[0] - previous_center[0]) ** 2

            +

            (center[1] - previous_center[1]) ** 2
        )


        # =================================================
        # STATIONARY
        # =================================================

        if movement <= MOVEMENT_THRESHOLD:

            if data["stationary_start"] is None:

                data["stationary_start"] = time.time()


            data["stationary_time"] = (

                time.time()

                -

                data["stationary_start"]
            )


        else:

            data["stationary_start"] = None

            data["stationary_time"] = 0

            data["away_start"] = None

            data["abandoned"] = False


        data["previous_center"] = center


        # =================================================
        # FIND NEAREST PERSON
        # =================================================

        nearest_distance = float("inf")

        nearest_person = None


        for person in persons:

            person_center = person["center"]


            distance = math.sqrt(

                (center[0] - person_center[0]) ** 2

                +

                (center[1] - person_center[1]) ** 2
            )


            if distance < nearest_distance:

                nearest_distance = distance

                nearest_person = person


        # =================================================
        # PERSON NEAR BAG
        # =================================================

        if nearest_person is not None:

            if nearest_distance <= PERSON_AWAY_DISTANCE:

                data["near_person"] = True

                data["away_start"] = None

                data["abandoned"] = False


        # =================================================
        # PERSON AWAY FROM BAG
        # =================================================

        if (

            data["near_person"]

            and

            nearest_distance > PERSON_AWAY_DISTANCE
        ):

            if data["away_start"] is None:

                data["away_start"] = time.time()


            away_time = (

                time.time()

                -

                data["away_start"]
            )


            # =================================================
            # ABANDONED CONDITION
            # =================================================

            if (

                data["stationary_time"]

                >= STATIONARY_TIME_THRESHOLD

                and

                away_time

                >= PERSON_AWAY_TIME
            ):

                data["abandoned"] = True


        # =================================================
        # DISPLAY STATUS
        # =================================================

        if data["abandoned"]:

            box_color = (0, 0, 255)

            status = "ABANDONED"


        elif (

            data["stationary_time"]

            >= STATIONARY_TIME_THRESHOLD
        ):

            box_color = (0, 165, 255)

            status = "STATIONARY"


        else:

            box_color = (0, 255, 0)

            status = "MOVING"


        # =================================================
        # BAG BOX
        # =================================================

        cv2.rectangle(

            frame,

            (x1, y1),

            (x2, y2),

            box_color,

            3
        )


        cv2.circle(

            frame,

            center,

            5,

            (0, 0, 255),

            -1
        )


        cv2.putText(

            frame,

            f"HANDBAG ID: {bag_id}",

            (x1, max(25, y1 - 40)),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.6,

            box_color,

            2
        )


        cv2.putText(

            frame,

            f"{status}",

            (x1, y2 + 25),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.7,

            box_color,

            2
        )


        cv2.putText(

            frame,

            f"Stationary: {data['stationary_time']:.1f}s",

            (x1, y2 + 50),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.55,

            box_color,

            2
        )


        if nearest_person is not None:

            cv2.putText(

                frame,

                f"Person distance: {nearest_distance:.0f}px",

                (x1, y2 + 75),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.55,

                box_color,

                2
            )


            # Draw relationship line

            cv2.line(

                frame,

                center,

                nearest_person["center"],

                (255, 255, 255),

                2
            )


    # =====================================================
    # GLOBAL ALERT
    # =====================================================

    abandoned = False


    for bag_id in bag_history:

        if bag_history[bag_id]["abandoned"]:

            abandoned = True

            break


    if abandoned:

        # Red alert banner

       

        cv2.rectangle(

            frame,

            (0, 0),

            (frame.shape[1], 65),

            (0, 0, 255),

            -1
        )


        cv2.putText(

            frame,

            "!!! ABANDONED OBJECT DETECTED !!!",

            (25, 43),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.9,

            (255, 255, 255),

            3
        )


        if not alert_saved:
        
            timestamp = time.strftime(
                    "%Y-%m-%d_%H-%M-%S"
                )
        
            filename = (
                    f"abandoned_{timestamp}.jpg"
                )
        
            output_path = os.path.join(
                    OUTPUT_FOLDER,
                    filename
                )
        
            cv2.imwrite(
                    output_path,
                    frame
                )
        
            print(
                    f"Evidence saved: {output_path}"
                )


                # Save event to CSV

        with open(
            LOG_FILE,
            "a",
            newline=""
        ) as file:

            writer = csv.writer(file)

            writer.writerow([
                timestamp,
                bag_id,
                f"{confidence:.3f}",
                f"{data['stationary_time']:.1f}",
                "ABANDONED"
            ])

        print(
            f"Event logged: {LOG_FILE}"
        )
        
        alert_saved = True


    else:

        cv2.putText(

            frame,

            "SYSTEM STATUS: MONITORING",

            (20, 35),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.7,

            (0, 255, 0),

            2
        )


    # =====================================================
    # SHOW VIDEO
    # =====================================================

    cv2.imshow(

        "Abandoned Object Detection",

        frame
    )

    out.write(frame)


    if cv2.waitKey(1) & 0xFF == ord("q"):

        break


# =========================================================
# CLEANUP
# =========================================================

cap.release()
out.release()

cv2.destroyAllWindows()

print("Detection stopped.")