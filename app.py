from flask import Flask, render_template, request, redirect, url_for, send_from_directory
import os
import subprocess
import sys
import glob
import csv

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
OUTPUT_FOLDER = "outputs"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/outputs/<filename>")
def output_file(filename):
    return send_from_directory(
        OUTPUT_FOLDER,
        filename
    )


@app.route("/upload", methods=["POST"])
def upload():

    if "video" not in request.files:
        return redirect(url_for("home"))

    video = request.files["video"]

    if video.filename == "":
        return redirect(url_for("home"))

    filepath = os.path.join(
        app.config["UPLOAD_FOLDER"],
        video.filename
    )

    video.save(filepath)

    print("Starting YOLO detection...")
    print("Input video:", filepath)

    try:

        result = subprocess.run(
            [
                sys.executable,
                "yolo_detector.py",
                filepath
            ],
            capture_output=True,
            text=True
        )

        print("Detector output:")
        print(result.stdout)

        if result.stderr:
            print("Detector errors:")
            print(result.stderr)

        # -----------------------------------------
        # COUNT ABANDONED OBJECT ALERTS
        # -----------------------------------------

        log_file = os.path.join(
            OUTPUT_FOLDER,
            "abandoned_events.csv"
        )

        alert_count = 0

        if os.path.exists(log_file):

            try:

                with open(
                    log_file,
                    "r",
                    newline=""
                ) as file:

                    reader = csv.DictReader(file)

                    for row in reader:

                        if row.get("Event") == "ABANDONED":
                            alert_count += 1

            except Exception as e:

                print("Could not read event log:", e)


        # -----------------------------------------
        # FIND LATEST EVIDENCE IMAGE
        # -----------------------------------------

        evidence_files = glob.glob(
            os.path.join(
                OUTPUT_FOLDER,
                "abandoned_*.jpg"
            )
        )

        latest_evidence = None

        if evidence_files:

            latest_evidence = max(
                evidence_files,
                key=os.path.getmtime
            )


        # -----------------------------------------
        # EVIDENCE HTML
        # -----------------------------------------

        if latest_evidence:

            evidence_name = os.path.basename(
                latest_evidence
            )

            evidence_html = f"""
            <h3>Evidence Screenshot</h3>

            <img
                src="/outputs/{evidence_name}"
                width="700"
                style="border-radius:10px;"
            >
            """

        else:

            evidence_html = """
            <p>
                No abandoned-object evidence screenshot found.
            </p>
            """


        # -----------------------------------------
        # RESULT PAGE
        # -----------------------------------------

        return f"""
        <!DOCTYPE html>

        <html>

        <head>

            <title>Detection Results</title>

            <style>

                body {{
                    background:#111827;
                    color:white;
                    font-family:Arial;
                    text-align:center;
                    padding:40px;
                }}

                .card {{
                    background:#1f2937;
                    padding:30px;
                    border-radius:15px;
                    max-width:900px;
                    margin:auto;
                }}

                .alert {{
                    font-size:30px;
                    margin:20px;
                }}

                .success {{
                    color:#22c55e;
                }}

                .danger {{
                    color:#ef4444;
                }}

                img {{
                    max-width:100%;
                    margin-top:15px;
                }}

                a {{
                    color:#60a5fa;
                    text-decoration:none;
                    font-size:18px;
                }}

            </style>

        </head>

        <body>

            <div class="card">

                <h1>Detection Completed</h1>

                <p>
                    Video:
                    <b>{video.filename}</b>
                </p>

                <hr>

                <div class="alert">

                    Abandoned Object Alerts:

                    <b class="danger">
                        {alert_count}
                    </b>

                </div>

                {evidence_html}

                <br><br>

                <a href="/">
                    ← Back to Dashboard
                </a>

            </div>

        </body>

        </html>
        """


    except Exception as e:

        return f"""
        <h2>Detection Error</h2>

        <p>{str(e)}</p>

        <br>

        <a href="/">
            Back to Dashboard
        </a>
        """


if __name__ == "__main__":

    app.run(debug=True)