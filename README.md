# AI-Powered Grid Surveillance

AI-based surveillance and threat detection system designed for critical infrastructure and multi-site security monitoring.

## Features

- Human Detection
- Human Tracking
- Vehicle Detection & Classification
- Face Detection
- ANPR / Number Plate Recognition
- Virtual Fence / Restricted-Zone Detection
- Suspicious Activity Detection
- Night-Time Movement Detection
- Real-Time Alerts
- Event Logging
- Existing CCTV Integration
- Command & Control Integration
- Remote / Multi-Site Deployment
- Database
- Offline / Edge Operation
- Risk Scoring Engine
- Incident Replay — 10 sec before + event + 10 sec after
- Explainable Alerts

## Core Flow

CCTV / Sensors  
↓  
AI Detection & Tracking  
↓  
Risk Scoring  
↓  
Threat Classification  
↓  
Real-Time Alert  
↓  
Command & Control  
↓  
Incident Logging & Replay

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/manyaruhela2005-bit/Border-Surveillance.git
cd Border-Surveillance
```

### 2. Install Dependencies

Create and activate a Python virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

Install the required Python packages:

```bash
pip install -r requirements.txt
```

## AI Models

The system uses trained and pre-trained AI models for detection, tracking, and face recognition.

### Human Detection

**Model:** `best.onnx`

**Location:**

```text
runs/detect/runs/human_detection/crowdhuman/weights/best.onnx
```

Used to detect humans in surveillance images, videos, or camera streams.

### Face Detection

**Model:** `best.pt`

**Location:**

```text
runs/detect/runs/face_detection/wider_face-2/weights/best.pt
```

Used to detect faces in surveillance footage.

### Face Recognition

**Model:** `w600k_r50.onnx`

**Location:**

```text
models/w600k_r50.onnx
```

Used for extracting facial features and performing face recognition.

> Training datasets are not included in the GitHub repository. The trained model weights required for inference are included.

## Running the Project

The project can be run using Docker Compose.

### Using Docker Compose

Make sure Docker Desktop is installed and running.

From the project root directory:

```bash
docker compose up --build
```

For NVIDIA GPU-enabled systems:

```bash
docker compose -f docker-compose.gpu.yml up --build
```

To stop the application:

```bash
docker compose down
```

The Docker Compose configuration starts the required services for the application.
