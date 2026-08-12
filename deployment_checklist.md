# Deployment Checklist & Production Guide

This guide details all the necessary files, paths, and server configuration steps to deploy the Street Cleanliness AI application successfully on your production server.

---

## 1. Required Files Checklist

Only copy the following files to your production server:

| Folder | Path on Server | Description | Required? |
| :--- | :--- | :--- | :--- |
| **Frontend** | `frontend/index.html` | The HTML5 User Dashboard page. | **Yes** |
| **Backend** | `backend/app.py` | FastAPI application file. | **Yes** |
| **Backend** | `backend/requirements.txt` | Python packages list. | **Yes** |
| **Backend** | `backend/yolov8m.pt` | Pretrained YOLOv8 medium model weights (general objects). | **Yes** |

> [!NOTE]
> All other files in the workspace (like datasets, logs, training cache files, raw images, and scripts under `model/`) are for local training/debugging and are **not** needed on the server.

---

## 2. Step-by-Step Server Setup

### A. Backend Deployment (FastAPI)
1. **Transfer Files**: Copy the `backend/` folder onto your server directory.
2. **Install Python**: Make sure Python 3.10 or higher is installed on the server.
3. **Initialize Virtual Environment**:
   Navigate to the backend directory on the server and run:
   ```bash
   python -m venv .venv
   ```
4. **Activate Virtual Environment**:
   * **Linux/macOS**: `source .venv/bin/activate`
   * **Windows**: `.venv\Scripts\activate`
5. **Install Dependencies**:
   Install all package requirements:
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```
6. **Set Environment Variables (Optional)**:
   By default, the backend connects to your Roboflow cloud API. If you need to override it, set these variables in your shell environment:
   ```bash
   export ROBOFLOW_API_KEY="WKuLrgdG5W1bcAm4P2QH"
   export ROBOFLOW_API_URL="https://detect.roboflow.com"
   ```
7. **Start Backend Server**:
   Start the FastAPI app using Uvicorn:
   ```bash
   python -m uvicorn app:app --host 0.0.0.0 --port 8000
   ```
   *(For production, it is highly recommended to run this as a daemon system service e.g., using Systemd on Linux).*

---

### B. Frontend Deployment (Static Files)
1. **Transfer File**: Copy the `frontend/index.html` file to your web server's public root directory (e.g., Nginx, Apache, IIS, or AWS S3).
2. **Point UI to Server Backend**:
   Open `frontend/index.html` and locate **line 621**:
   ```javascript
   const API_URL = 'http://127.0.0.1:8000/analyze';
   ```
   Change `'http://127.0.0.1:8000/analyze'` to match your server's public IP address or domain name:
   ```javascript
   const API_URL = 'http://<YOUR_SERVER_IP>:8000/analyze';
   ```
3. **Configure Web Server (e.g., Nginx)**:
   Map HTTP traffic to serve `index.html` as the default root page.
