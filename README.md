# Abandoned Object Detection using YOLO and OpenCV

A computer vision project that detects unattended or abandoned objects (such as bags, backpacks, or suitcases) in video feeds using **YOLO (You Only Look Once)** and **OpenCV**.

## 📌 Overview
This system monitors real-time webcam streams or pre-recorded surveillance footage to identify stationary objects left behind without an owner nearby. When an object remains unattended for a set threshold of time, the system flags it and triggers an alert.

## ✨ Features
- **Real-time Object Detection:** Uses YOLO to accurately detect people and target objects (e.g., backpacks, handbags, suitcases).
- **Stationary Object Tracking:** Tracks object coordinates across frames to determine if an item has stopped moving.
- **Owner Proximity Check:** Calculates the distance between the stationary object and nearby people to confirm if it is unattended.
- **Customizable Alert Timer:** Flags the item as "Abandoned" after remaining unattended for a specified number of seconds.

## 🛠️ Tech Stack
- **Language:** Python 3.x
- **Computer Vision:** OpenCV (`opencv-python`)
- **Object Detection:** YOLO (`ultralytics` / YOLOv8 or Darknet)
- **Numerical Processing:** NumPy

## 🚀 Getting Started

### Prerequisites
Make sure you have Python installed, then install the required libraries:
```bash
pip install opencv-python numpy ultralytics
```

### Installation
1. Clone this repository:
   ```bash
   git clone https://github.com
   ```
2. Navigate to the project directory:
   ```bash
   cd abandoned-object-detection
   ```

### Usage
Run the main detection script with a video file or webcam:
```bash
python main.py --source path/to/video.mp4
```
*(To use your default webcam, pass `--source 0` or update the video source path inside your script.)*

## ⚙️ How It Works
1. **Detection:** Each video frame is passed through the YOLO model to get bounding boxes for people and luggage/objects.
2. **Tracking:** The script assigns IDs to detected objects and monitors their center coordinates over time.
3. **Timer & Distance Logic:** If an object stays in the same spot and no person is detected within a set pixel radius, a timer starts.
4. **Alert:** Once the timer exceeds the threshold (e.g., 10 seconds), the bounding box turns red and displays an **ABANDONED OBJECT** warning.

## 🤝 Contributing
Contributions, issues, and feature requests are welcome! Feel free to check the issues page or submit a pull request.

## 👤 Author
**Bhavik Bhagwat (xplizit95)**
- GitHub: github.com/xplizit95
- LinkedIn: https://www.linkedin.com/in/bhavik-bhagwat-80b805442

## 📄 License
This project is licensed under the MIT License.
