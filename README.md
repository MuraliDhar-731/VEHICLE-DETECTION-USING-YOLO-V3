# 🚗 Vehicle Detection using YOLOv3

Real-time vehicle detection and classification pipeline for traffic monitoring applications. Built as a B.Tech final year capstone project.

## 🎯 Objective

Detect and classify vehicles from video streams in real time, generating time-series statistics by vehicle type for traffic analysis and monitoring.

## ✨ Features
- 🔍 Real-time frame-by-frame vehicle detection
- 🚗 Multi-class vehicle classification (car, truck, bus, motorcycle)
- 📊 Time-series statistics by vehicle type
- ⚡ Optimised inference for continuous video stream processing
- 📹 Supports both video file and live camera input
- 📈 Traffic volume reporting and analytics

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Detection Model | YOLOv3 |
| Computer Vision | OpenCV |
| Language | Python 3.8+ |
| Data Processing | NumPy, Pandas |
| Visualisation | Matplotlib |

## 🚀 Quick Start

```bash
git clone https://github.com/MuraliDhar-731/Vehicle-Detection-YOLOv3
cd Vehicle-Detection-YOLOv3
pip install -r requirements.txt
python detect.py --source video.mp4
```

## 📁 Project Structure

```
Vehicle-Detection-YOLOv3/
├── detect.py           # Main detection script
├── models/             # YOLOv3 model weights
├── utils/              # Helper functions
├── data/               # Sample videos and images
├── output/             # Detection results and stats
└── requirements.txt
```

## 🏗️ Pipeline

```
Video Input → Frame Extraction → YOLOv3 Inference → 
Vehicle Classification → Bounding Box Drawing → 
Statistics Generation → Output Report
```

## 📊 Results
- Real-time inference on standard video streams
- Multi-class vehicle detection with bounding boxes
- Traffic statistics output by vehicle type per time interval
- Optimised for continuous monitoring workloads

---
*B.Tech Final Year Project — Raghu Institute of Technology*
