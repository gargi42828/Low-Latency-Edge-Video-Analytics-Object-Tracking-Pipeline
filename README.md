# Low-Latency Edge Video Analytics & Object Tracking Pipeline ⚡📊

A high-performance, real-time edge computer vision pipeline built to process live video feeds with sub-100ms processing delay. The system integrates **YOLO11** for rapid object detection and **ByteTrack** for persistent object identification tracking across sequential frames, all managed within a responsive **Streamlit** dashboard.

---

## 🚀 Key System Features
* **Sub-100ms Processing Latency:** Engineered for performance, tracking multiple moving subjects simultaneously on local CPU/GPU hardware.
* **Persistent Object Tracking:** Utilizing Kalman-filter based ByteTrack logic to maintain object ID assignment across frames, minimizing ID-swapping under spatial overlap.
* **Modern Web Dashboard UI:** Tailored with custom HTML/CSS glassmorphic UI components, real-time streaming displays, and telemetry metric nodes (FPS and processing delay).
* **Telemetry Data Counter:** Live-updating active class tracking tally displaying structural distribution percentages of objects in view.

---

## 🛠️ System Architecture

[ Built-in / USB Camera ] ──> [ Frame Extractor Loop (OpenCV) ]
│
▼
[ Streamlit UI Dashboard ] ◄── [ ByteTrack Engine + YOLO11 Engine ]


---

## 💻 Tech Stack
* **Language:** Python 3.10+
* **Inference Engine:** Ultralytics (YOLO11 Nano Core)
* **Object Association:** ByteTrack (Motion and Kalman Filter Matching)
* **Frame Manipulation:** OpenCV (Computer Vision Framework)
* **Dashboard Interface:** Streamlit Engine (Custom HTML/CSS injected styles)

---

## 📦 Local Installation & Setup

Follow these steps to deploy and execute the real-time analytics pipeline locally on your computer:

### 1. Clone the Workspace
```bash
git clone [https://github.com/gargi42828/Low-Latency Edge Video Analytics & Object Tracking Pipeline.git](https://github.com/gargi42828/Low-Latency Edge Video Analytics & Object Tracking Pipeline.git)
cd YOUR_REPOSITORY_NAME