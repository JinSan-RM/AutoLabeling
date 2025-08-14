#!/usr/bin/env python3
"""
AI 오토 라벨링 도구 - FastAPI 백엔드
"""

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import List, Optional
import cv2
import numpy as np
import torch
import base64
import io
import uuid
import os
import json
from datetime import datetime
from pathlib import Path
import aiofiles

# YOLO 모델 (예시 - 실제로는 ultralytics YOLO 사용)
try:
    # pip install ultralytics
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    print("⚠️ ultralytics가 설치되지 않음. 시뮬레이션 모드로 실행됩니다.")

app = FastAPI(title="AI 오토 라벨링 API", version="1.0.0")

# CORS 설정 (React 앱과 통신)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],  # React 개발 서버
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 데이터 모델
class DetectionResult(BaseModel):
    class_id: int
    class_name: str
    x: float
    y: float
    width: float
    height: float
    confidence: float

class InferenceResponse(BaseModel):
    success: bool
    detections: List[DetectionResult]
    image_id: str
    processing_time: float

class SaveLabelsRequest(BaseModel):
    image_id: str
    image_name: str
    labels: List[DetectionResult]

# 글로벌 변수
UPLOAD_DIR = Path("uploads")
LABELS_DIR = Path("labels")
UPLOAD_DIR.mkdir(exist_ok=True)
LABELS_DIR.mkdir(exist_ok=True)

# YOLO 모델 로드
model = None
if YOLO_AVAILABLE:
    try:
        # YOLOv8 모델 로드 (처음 실행 시 다운로드됨)
        model = YOLO('yolov8n.pt')  # nano 모델 (빠름)
        # model = YOLO('yolov8s.pt')  # small 모델 (더 정확)
        # model = YOLO('yolov8m.pt')  # medium 모델 (균형)
        print("✅ YOLO 모델 로드 완료")
    except Exception as e:
        print(f"❌ YOLO 모델 로드 실패: {e}")
        model = None

# YOLO 클래스 이름 (COCO 데이터셋)
YOLO_CLASSES = [
    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
    'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat',
    'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack',
    'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
    'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
    'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
    'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake',
    'chair', 'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop',
    'mouse', 'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink',
    'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
]

def base64_to_opencv(base64_string):
    """Base64 이미지를 OpenCV 형식으로 변환"""
    try:
        # data:image/jpeg;base64, 부분 제거
        if ',' in base64_string:
            base64_string = base64_string.split(',')[1]
        
        # Base64 디코딩
        image_data = base64.b64decode(base64_string)
        
        # 바이트를 numpy 배열로 변환
        nparr = np.frombuffer(image_data, np.uint8)
        
        # OpenCV 이미지로 디코딩
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        return image
    except Exception as e:
        print(f"Base64 변환 오류: {e}")
        return None

def run_yolo_inference(image):
    """YOLO 모델로 추론 실행"""
    if model is None:
        # 모델이 없으면 시뮬레이션 결과 반환
        return simulate_yolo_results()
    
    try:
        # YOLO 추론 실행
        results = model(image, conf=0.5)  # 신뢰도 0.5 이상
        
        detections = []
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    # 바운딩 박스 좌표 (xyxy 형식)
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    
                    # YOLO 형식으로 변환 (중심점 + 크기, 정규화)
                    img_h, img_w = image.shape[:2]
                    center_x = (x1 + x2) / 2 / img_w
                    center_y = (y1 + y2) / 2 / img_h
                    width = (x2 - x1) / img_w
                    height = (y2 - y1) / img_h
                    
                    # 클래스 정보
                    class_id = int(box.cls[0])
                    confidence = float(box.conf[0])
                    class_name = YOLO_CLASSES[class_id] if class_id < len(YOLO_CLASSES) else f"class_{class_id}"
                    
                    detections.append(DetectionResult(
                        class_id=class_id,
                        class_name=class_name,
                        x=center_x,
                        y=center_y,
                        width=width,
                        height=height,
                        confidence=confidence
                    ))
        
        return detections
    
    except Exception as e:
        print(f"YOLO 추론 오류: {e}")
        return simulate_yolo_results()

def simulate_yolo_results():
    """YOLO 시뮬레이션 결과"""
    import random
    
    num_detections = random.randint(1, 4)
    detections = []
    
    for i in range(num_detections):
        class_id = random.randint(0, min(len(YOLO_CLASSES) - 1, 20))
        detections.append(DetectionResult(
            class_id=class_id,
            class_name=YOLO_CLASSES[class_id],
            x=0.2 + random.random() * 0.6,
            y=0.2 + random.random() * 0.6,
            width=0.1 + random.random() * 0.3,
            height=0.1 + random.random() * 0.3,
            confidence=0.5 + random.random() * 0.5
        ))
    
    return detections

# API 엔드포인트들

@app.get("/")
async def root():
    return {"message": "AI 오토 라벨링 API 서버", "status": "실행 중"}

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "yolo_available": YOLO_AVAILABLE,
        "model_loaded": model is not None,
        "timestamp": datetime.now().isoformat()
    }

@app.post("/api/inference", response_model=InferenceResponse)
async def run_inference(
    image_data: str,  # Base64 인코딩된 이미지
    image_id: Optional[str] = None
):
    """이미지에 대해 YOLO 추론 실행"""
    start_time = datetime.now()
    
    try:
        # Base64 이미지를 OpenCV 형식으로 변환
        image = base64_to_opencv(image_data)
        if image is None:
            raise HTTPException(status_code=400, detail="이미지 디코딩 실패")
        
        # YOLO 추론 실행
        detections = run_yolo_inference(image)
        
        # 처리 시간 계산
        processing_time = (datetime.now() - start_time).total_seconds()
        
        # 이미지 ID 생성 (없으면)
        if not image_id:
            image_id = str(uuid.uuid4())
        
        return InferenceResponse(
            success=True,
            detections=detections,
            image_id=image_id,
            processing_time=processing_time
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"추론 실패: {str(e)}")

@app.post("/api/upload")
async def upload_image(file: UploadFile = File(...)):
    """이미지 파일 업로드"""
    try:
        # 파일 확장자 검증
        if not file.content_type.startswith('image/'):
            raise HTTPException(status_code=400, detail="이미지 파일만 업로드 가능합니다")
        
        # 고유 파일명 생성
        file_id = str(uuid.uuid4())
        file_extension = Path(file.filename).suffix
        saved_filename = f"{file_id}{file_extension}"
        file_path = UPLOAD_DIR / saved_filename
        
        # 파일 저장
        async with aiofiles.open(file_path, 'wb') as f:
            content = await file.read()
            await f.write(content)
        
        return {
            "success": True,
            "file_id": file_id,
            "filename": file.filename,
            "saved_path": str(file_path),
            "size": len(content)
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"업로드 실패: {str(e)}")

@app.post("/api/save-labels")
async def save_labels(request: SaveLabelsRequest):
    """라벨을 YOLO 형식 텍스트 파일로 저장"""
    try:
        # 파일명에서 확장자 제거하고 .txt 추가
        label_filename = Path(request.image_name).stem + ".txt"
        label_path = LABELS_DIR / label_filename
        
        # YOLO 형식으로 라벨 데이터 변환
        yolo_labels = []
        for label in request.labels:
            yolo_line = f"{label.class_id} {label.x:.6f} {label.y:.6f} {label.width:.6f} {label.height:.6f}"
            yolo_labels.append(yolo_line)
        
        # 파일 저장
        async with aiofiles.open(label_path, 'w') as f:
            await f.write('\n'.join(yolo_labels))
        
        return {
            "success": True,
            "label_file": str(label_path),
            "labels_count": len(request.labels)
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"라벨 저장 실패: {str(e)}")

@app.get("/api/labels/{filename}")
async def get_labels(filename: str):
    """저장된 라벨 파일 다운로드"""
    label_path = LABELS_DIR / filename
    
    if not label_path.exists():
        raise HTTPException(status_code=404, detail="라벨 파일을 찾을 수 없습니다")
    
    return FileResponse(
        path=label_path,
        filename=filename,
        media_type='text/plain'
    )

@app.get("/api/classes")
async def get_classes():
    """사용 가능한 클래스 목록 반환"""
    return {
        "classes": YOLO_CLASSES,
        "total": len(YOLO_CLASSES)
    }

# 정적 파일 서빙 (React 빌드 파일용)
# app.mount("/", StaticFiles(directory="build", html=True), name="static")

if __name__ == "__main__":
    import uvicorn
    
    print("🚀 AI 오토 라벨링 FastAPI 서버 시작")
    print("📋 사용 가능한 엔드포인트:")
    print("  - GET  /health          : 서버 상태 확인")
    print("  - POST /api/inference   : AI 추론 실행")
    print("  - POST /api/upload      : 이미지 업로드")
    print("  - POST /api/save-labels : 라벨 저장")
    print("  - GET  /api/classes     : 클래스 목록")
    print()
    
    uvicorn.run(
        "main:app",  # 이 파일명이 main.py라고 가정
        host="0.0.0.0",
        port=8000,
        reload=True  # 개발 모드
    )