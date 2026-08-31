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

Install the backend Python dependencies:

```bash
cd backend
pip install -r requirements.txt
cd ..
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

## Testing

The system can be tested using supported camera, video, or image inputs depending on the enabled surveillance module.

### Human Detection

The trained human detection model detects people in the surveillance feed and generates bounding boxes around detected humans.

### Human Tracking

Detected humans can be tracked across consecutive frames to maintain consistent tracking identities.

### Face Detection

The face detection model identifies faces present in the surveillance input.

### Face Recognition

The face recognition model extracts facial features and can be used to match detected faces with the available face database.

### Vehicle Detection & Classification

The system detects vehicles and classifies them according to the supported vehicle categories.

### Virtual Fence / Restricted Zone

A restricted zone can be defined in the surveillance area. When a tracked person enters the configured zone, the system can generate a security alert.

### Real-Time Alerts

Security alerts are generated when configured detection rules or threat conditions are triggered.

### Event Logging

Detected events and alerts can be recorded for later review and analysis.

### Incident Replay

Security incidents can be reviewed using the recorded footage surrounding the event, including the configured pre-event and post-event duration.

## Project Structure

```text
Border-Surveillance/
├── backend/        # Backend API and server-side logic
├── frontend/       # Frontend user interface
├── docker/         # Docker-related configuration
├── models/         # AI model files
├── nginx/          # Nginx configuration
├── runs/           # Trained model outputs and inference files
├── scripts/        # Utility and automation scripts
├── weights/        # Model weights
├── Dockerfile.api
├── Dockerfile.frontend
├── Dockerfile.worker
├── docker-compose.yml
├── docker-compose.gpu.yml
├── .env.example
├── .gitignore
└── README.md
```

## Important Notes

- The project is designed for AI-based surveillance and threat detection.
- Large training datasets are intentionally excluded from the GitHub repository.
- Required inference model weights are included in the repository through Git LFS where applicable.
- Configure the required environment variables before running the application.
- GPU acceleration can be used on supported NVIDIA systems.
- The system can be extended for CCTV, edge devices, and multi-site surveillance deployments.

  ### Model Test Commands

The following test scripts are included in the backend for validating the main computer vision modules.

#### Human Detection

```bash
python backend/test_human_detection.py
```

Opens the camera feed and detects humans in real time.

#### Face Detection

```bash
python backend/test_face_detection.py
```

Opens the camera feed and detects faces in real time.

#### Face Recognition

```bash
python backend/test_face_recognition.py
```

Runs the face recognition pipeline using the configured face recognition model.

#### Human Tracking

```bash
python backend/test_tracking.py
```

Opens the camera feed and tracks detected people across frames.
