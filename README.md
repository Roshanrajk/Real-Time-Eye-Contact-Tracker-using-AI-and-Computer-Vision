# 🎥 Real-Time Eye Contact Tracker using AI and Computer Vision

An advanced **exam/interview proctoring system** that combines **computer vision, audio analysis, and process monitoring** into one unified dashboard with a modern GUI (CustomTkinter).

---

## 🚀 Features

- **Video-based monitoring**
  - Face detection & tracking
  - Iris & pupil gaze tracking
  - Head-pose estimation (yaw/pitch calibration)
  - Multiple faces detection
  - Face not visible / obstructed detection
  - Mouth movement (possible speaking) detection
  - Evidence snapshots saved automatically

- **Audio monitoring**
  - Automatic background noise calibration
  - User-adjustable **decibel threshold** slider
  - Live decibel meter with visualization
  - Sustained noise detection (warnings + elimination)

- **Process monitoring**
  - Monitors background processes in real-time
  - Flags suspicious processes (AI tools, cheats, browsers, etc.)
  - Safe whitelist for common system processes
  - Manually tag or whitelist processes from UI

- **User interface**
  - Built with **CustomTkinter** (falls back to Tkinter if not installed)
  - Live webcam preview with HUD overlays
  - Threat log with timestamps and evidence paths
  - Session start/stop with candidate info
  - JSON report auto-saved at the end of session
  - Evidence images saved for violations

---

## 📂 Project Structure

```
ROEM.py      # Main Python script (dashboard + proctor + process monitor)
evidence/        # Evidence screenshots (auto-created)
reports/         # Session reports in JSON (auto-created)
```

---

## 🛠️ Installation

### 1. Clone the repository
```bash
git clone https://github.com/Roshanrajk/Real-Time-Eye-Contact-Tracker-using-AI-and-Computer-Vision.git
cd Real-Time-Eye-Contact-Tracker-using-AI-and-Computer-Vision
```

### 2. Create a virtual environment (recommended)
```bash
python -m venv veno
source veno/bin/activate   # On Linux/macOS
veno\Scripts\activate      # On Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

---

## 📦 Requirements

- Python **3.10+**  
- [OpenCV](https://pypi.org/project/opencv-python/)  
- [MediaPipe](https://pypi.org/project/mediapipe/)  
- [CustomTkinter](https://pypi.org/project/customtkinter/)  
- [Pillow](https://pypi.org/project/pillow/)  
- [sounddevice](https://pypi.org/project/sounddevice/)  
- [numpy](https://pypi.org/project/numpy/)  
- [psutil](https://pypi.org/project/psutil/)  

Example install:
```bash
pip install opencv-python mediapipe customtkinter pillow sounddevice numpy psutil
```

---

## ▶️ Usage

Run the dashboard:
```bash
python ROEM.py
```

### Workflow
1. Enter candidate **name** and **position**.  
2. Press **Start** to begin session.  
3. Look naturally at the screen during the **4.5s calibration**.  
4. System will track gaze, head-pose, mouth movement, faces, and audio.  
5. Suspicious background processes will appear in the **Process Monitor** panel.  
6. Stop session → a **JSON report** will be saved in `reports/`.

---

## 📑 Reports & Evidence

- **Reports** → JSON files stored in `reports/`  
- **Evidence** → Snapshots saved in `evidence/` with timestamps  

## ⚡ Future Improvements

- Save **short video clips** for violations  
- Cloud integration for storing reports securely  
- Browser lock integration for exams  
- AI-based lip movement detection  

---
---

## 👥 Contributors

This project was developed as part of our B.Tech Minor Project by:

- **Edwin Saji**  
- **R. Roshan**  
- **Deepanshu Dahiya**  
- **Disha Gupta**  

---

