#!/usr/bin/env python3
"""
AI Hub 데이터를 YOLO 형식으로 변환하는 전용 도구
"""

import json
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Union
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
import logging
import yaml

# 로깅 설정
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class AIHubToYOLO:
    """AI Hub 데이터를 YOLO 형식으로 변환"""
    
    def __init__(self, source_path: str, target_path: str):
        self.source_path = Path(source_path)
        self.target_path = Path(target_path)
        
        # YOLO 디렉토리 구조 생성
        self.images_train_dir = self.target_path / "images" / "train"
        self.images_val_dir = self.target_path / "images" / "val"
        self.labels_train_dir = self.target_path / "labels" / "train"
        self.labels_val_dir = self.target_path / "labels" / "val"
        
        for dir_path in [self.images_train_dir, self.images_val_dir, 
                        self.labels_train_dir, self.labels_val_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)
        
        self.class_names = set()
        self.class_to_id = {}
    
    def convert(self, 
                image_key: str = "file_name",
                bbox_key: str = "bbox", 
                category_key: str = "category_id",
                train_ratio: float = 0.8):
        """
        AI Hub 데이터를 YOLO 형식으로 변환
        
        Args:
            image_key: JSON에서 이미지 파일명을 나타내는 키
            bbox_key: JSON에서 바운딩박스를 나타내는 키 
            category_key: JSON에서 카테고리를 나타내는 키
            train_ratio: 훈련/검증 데이터 분할 비율
        """
        
        logger.info("YOLO 형식 변환 시작")
        
        # JSON 파일 찾기
        json_files = list(self.source_path.rglob("*.json"))
        if not json_files:
            logger.error("JSON 파일을 찾을 수 없습니다")
            return False
        
        logger.info(f"발견된 JSON 파일: {len(json_files)}개")
        
        all_data = []
        
        # 각 JSON 파일 처리
        for json_file in json_files:
            try:
                with open(json_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                # 데이터 형식에 따라 처리
                if self._is_coco_format(data):
                    items = self._process_coco_format(data, image_key, bbox_key, category_key)
                else:
                    items = self._process_custom_format(data, image_key, bbox_key, category_key)
                
                all_data.extend(items)
                logger.info(f"{json_file.name} 처리 완료: {len(items)}개 항목")
                
            except Exception as e:
                logger.error(f"JSON 파일 처리 실패 {json_file}: {e}")
                continue
        
        if not all_data:
            logger.error("처리할 데이터가 없습니다")
            return False
        
        # 클래스 ID 매핑 생성
        self.class_names = sorted(self.class_names)
        self.class_to_id = {name: i for i, name in enumerate(self.class_names)}
        
        logger.info(f"총 {len(all_data)}개 이미지, {len(self.class_names)}개 클래스")
        logger.info(f"클래스: {self.class_names}")
        
        # Train/Val 분할
        if len(all_data) > 1:
            train_data, val_data = train_test_split(
                all_data, 
                train_size=train_ratio, 
                random_state=42
            )
        else:
            train_data, val_data = all_data, []
        
        # 데이터 변환 및 저장
        train_count = self._save_yolo_data(train_data, "train")
        val_count = self._save_yolo_data(val_data, "val") if val_data else 0
        
        # YAML 설정 파일 생성
        self._create_yaml_config()
        
        # 학습 스크립트 생성
        self._create_training_script()
        
        logger.info(f"YOLO 변환 완료!")
        logger.info(f"- 훈련 데이터: {train_count}개")
        logger.info(f"- 검증 데이터: {val_count}개")
        logger.info(f"- 클래스 수: {len(self.class_names)}개")
        
        return True
    
    def _is_coco_format(self, data: Dict) -> bool:
        """COCO 형식인지 확인"""
        return (isinstance(data, dict) and 
                'images' in data and 
                'annotations' in data and 
                'categories' in data)
    
    def _process_coco_format(self, data: Dict, image_key: str, 
                           bbox_key: str, category_key: str) -> List[Dict]:
        """COCO 형식 데이터 처리"""
        
        items = []
        
        # 이미지 정보 매핑
        image_info = {img['id']: img for img in data.get('images', [])}
        
        # 카테고리 정보 처리
        categories = {}
        for cat in data.get('categories', []):
            cat_id = cat.get('id')
            cat_name = cat.get('name', f'class_{cat_id}')
            categories[cat_id] = cat_name
            self.class_names.add(cat_name)
        
        # 어노테이션을 이미지별로 그룹화
        annotations_by_image = {}
        for ann in data.get('annotations', []):
            image_id = ann.get('image_id')
            if image_id not in annotations_by_image:
                annotations_by_image[image_id] = []
            annotations_by_image[image_id].append(ann)
        
        # 이미지별 처리
        for image_id, annotations in annotations_by_image.items():
            if image_id not in image_info:
                continue
            
            img_info = image_info[image_id]
            filename = img_info.get(image_key, '')
            
            # 이미지 파일 찾기
            image_path = self._find_image_path(filename)
            if not image_path:
                logger.warning(f"이미지를 찾을 수 없음: {filename}")
                continue
            
            # YOLO 어노테이션 변환
            yolo_annotations = []
            img_width = img_info.get('width', 0)
            img_height = img_info.get('height', 0)
            
            # 이미지에서 크기 정보 읽기 (JSON에 없는 경우)
            if not img_width or not img_height:
                try:
                    img = cv2.imread(str(image_path))
                    img_height, img_width = img.shape[:2]
                except:
                    logger.warning(f"이미지 크기 정보를 읽을 수 없음: {image_path}")
                    continue
            
            for ann in annotations:
                bbox = ann.get('bbox', [])
                cat_id = ann.get('category_id')
                
                if len(bbox) >= 4 and cat_id in categories:
                    # COCO bbox: [x, y, width, height]
                    x, y, w, h = bbox[:4]
                    
                    # YOLO 형식으로 변환 (normalized center coordinates)
                    x_center = (x + w / 2) / img_width
                    y_center = (y + h / 2) / img_height
                    width = w / img_width
                    height = h / img_height
                    
                    # 범위 체크 (0~1)
                    if (0 <= x_center <= 1 and 0 <= y_center <= 1 and 
                        0 < width <= 1 and 0 < height <= 1):
                        
                        cat_name = categories[cat_id]
                        yolo_annotations.append({
                            'class_name': cat_name,
                            'bbox': [x_center, y_center, width, height]
                        })
            
            if yolo_annotations:
                items.append({
                    'image_path': image_path,
                    'annotations': yolo_annotations,
                    'width': img_width,
                    'height': img_height
                })
        
        return items
    
    def _process_custom_format(self, data: Dict, image_key: str, 
                             bbox_key: str, category_key: str) -> List[Dict]:
        """커스텀 형식 데이터 처리"""
        
        items = []
        
        # 데이터 구조 파악
        data_items = []
        if isinstance(data, list):
            data_items = data
        elif isinstance(data, dict):
            if 'data' in data:
                data_items = data['data']
            elif image_key in data:
                data_items = [data]
            else:
                # 최상위 레벨이 이미지 정보인 경우
                data_items = [data]
        
        for item in data_items:
            if not isinstance(item, dict):
                continue
            
            # 이미지 파일 찾기
            filename = item.get(image_key, '')
            image_path = self._find_image_path(filename)
            if not image_path:
                continue
            
            # 이미지 크기 정보
            img_width = item.get('width', 0)
            img_height = item.get('height', 0)
            
            if not img_width or not img_height:
                try:
                    img = cv2.imread(str(image_path))
                    img_height, img_width = img.shape[:2]
                except:
                    continue
            
            # 어노테이션 처리
            yolo_annotations = []
            
            # 어노테이션이 별도 배열에 있는 경우
            annotations = item.get('annotations', [])
            if not annotations and bbox_key in item:
                # 단일 객체인 경우
                annotations = [item]
            
            for ann in annotations:
                if not isinstance(ann, dict) or bbox_key not in ann:
                    continue
                
                bbox = ann.get(bbox_key, [])
                category = ann.get(category_key, ann.get('category', 'object'))
                
                if len(bbox) >= 4:
                    self.class_names.add(str(category))
                    
                    # bbox 형식 판단 및 변환
                    x, y, w, h = bbox[:4]
                    
                    # 이미 normalized된 경우인지 확인
                    if all(0 <= val <= 1 for val in bbox[:4]):
                        # 이미 normalized
                        x_center, y_center, width, height = x, y, w, h
                    else:
                        # pixel 좌표인 경우 normalize
                        x_center = (x + w / 2) / img_width
                        y_center = (y + h / 2) / img_height
                        width = w / img_width
                        height = h / img_height
                    
                    # 범위 체크
                    if (0 <= x_center <= 1 and 0 <= y_center <= 1 and 
                        0 < width <= 1 and 0 < height <= 1):
                        
                        yolo_annotations.append({
                            'class_name': str(category),
                            'bbox': [x_center, y_center, width, height]
                        })
            
            if yolo_annotations:
                items.append({
                    'image_path': image_path,
                    'annotations': yolo_annotations,
                    'width': img_width,
                    'height': img_height
                })
        
        return items
    
    def _find_image_path(self, filename: str) -> Optional[Path]:
        """이미지 파일 경로 찾기"""
        if not filename:
            return None
        
        # 절대 경로인 경우
        if Path(filename).is_absolute() and Path(filename).exists():
            return Path(filename)
        
        # 상대 경로로 검색
        search_paths = [
            self.source_path / filename,
            self.source_path / "images" / filename,
            self.source_path / "data" / filename,
            self.source_path / "Image" / filename,
            self.source_path / "img" / filename,
        ]
        
        for path in search_paths:
            if path.exists():
                return path
        
        # 전체 검색
        filename_only = Path(filename).name
        found_files = list(self.source_path.rglob(filename_only))
        if found_files:
            return found_files[0]
        
        return None
    
    def _save_yolo_data(self, data_items: List[Dict], split: str) -> int:
        """YOLO 형식으로 데이터 저장"""
        
        images_dir = self.images_train_dir if split == "train" else self.images_val_dir
        labels_dir = self.labels_train_dir if split == "train" else self.labels_val_dir
        
        count = 0
        
        for i, item in enumerate(data_items):
            try:
                image_path = item['image_path']
                annotations = item['annotations']
                
                # 새 파일명 생성
                new_filename = f"{split}_{i:06d}{image_path.suffix}"
                new_image_path = images_dir / new_filename
                new_label_path = labels_dir / f"{split}_{i:06d}.txt"
                
                # 이미지 복사
                shutil.copy2(image_path, new_image_path)
                
                # 라벨 파일 생성
                with open(new_label_path, 'w') as f:
                    for ann in annotations:
                        class_name = ann['class_name']
                        class_id = self.class_to_id[class_name]
                        bbox = ann['bbox']
                        
                        # YOLO 형식: class_id x_center y_center width height
                        f.write(f"{class_id} {bbox[0]:.6f} {bbox[1]:.6f} {bbox[2]:.6f} {bbox[3]:.6f}\\n")
                
                count += 1
                
            except Exception as e:
                logger.error(f"{split} 데이터 저장 실패 {i}: {e}")
                continue
        
        return count
    
    def _create_yaml_config(self):
        """YOLO 설정 파일 생성"""
        
        config = {
            'path': str(self.target_path.absolute()),
            'train': 'images/train',
            'val': 'images/val',
            'test': '',  # 테스트 데이터 없음
            'nc': len(self.class_names),
            'names': self.class_names
        }
        
        yaml_path = self.target_path / "dataset.yaml"
        with open(yaml_path, 'w', encoding='utf-8') as f:
            yaml.dump(config, f, default_flow_style=False, allow_unicode=True)
        
        logger.info(f"YAML 설정 파일 생성: {yaml_path}")
    
    def _create_training_script(self):
        """YOLOv8 학습 스크립트 생성"""
        
        script_content = f'''#!/usr/bin/env python3
"""
YOLOv8 학습 스크립트 (AI Hub 데이터용)
"""

from ultralytics import YOLO
from pathlib import Path
import torch

def main():
    # GPU 확인
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"사용 디바이스: {{device}}")
    
    # 데이터셋 경로
    dataset_yaml = Path(__file__).parent / "dataset.yaml"
    
    # YOLOv8 모델 로드 (사전 훈련된 모델)
    model = YOLO('yolov8n.pt')  # nano 모델 (빠름)
    # model = YOLO('yolov8s.pt')  # small 모델
    # model = YOLO('yolov8m.pt')  # medium 모델
    # model = YOLO('yolov8l.pt')  # large 모델
    # model = YOLO('yolov8x.pt')  # extra large 모델
    
    # 학습 설정
    results = model.train(
        data=str(dataset_yaml),
        epochs=100,              # 에포크 수
        imgsz=640,              # 이미지 크기
        batch=16,               # 배치 크기
        device=device,
        project='runs/train',    # 결과 저장 디렉토리
        name='aihub_yolo',      # 실험 이름
        save=True,              # 모델 저장
        save_period=10,         # N 에포크마다 저장
        val=True,               # 검증 실행
        plots=True,             # 플롯 생성
        verbose=True,           # 자세한 로그
        patience=50,            # 조기 종료 patience
        # 데이터 증강 설정
        hsv_h=0.015,            # 색조 증강
        hsv_s=0.7,              # 채도 증강  
        hsv_v=0.4,              # 명도 증강
        degrees=0.0,            # 회전 각도
        translate=0.1,          # 이동
        scale=0.5,              # 크기 변경
        shear=0.0,              # 전단 변형
        perspective=0.0,        # 원근 변환
        flipud=0.0,             # 상하 뒤집기
        fliplr=0.5,             # 좌우 뒤집기
        mosaic=1.0,             # 모자이크 증강
        mixup=0.0,              # 믹스업 증강
    )
    
    print("\\n=== 학습 완료! ===")
    print(f"최고 mAP50: {{results.results_dict['metrics/mAP50(B)']:.3f}}")
    print(f"최고 mAP50-95: {{results.results_dict['metrics/mAP50-95(B)']:.3f}}")
    print(f"모델 저장 위치: {{results.save_dir}}")
    
    # 최고 성능 모델로 검증
    best_model = YOLO(results.save_dir / 'weights' / 'best.pt')
    
    # 검증 데이터로 평가
    val_results = best_model.val()
    print(f"\\n최종 검증 mAP50: {{val_results.box.map50:.3f}}")
    print(f"최종 검증 mAP50-95: {{val_results.box.map:.3f}}")
    
    # 추론 예시
    print("\\n추론 테스트 실행 중...")
    test_results = best_model(source='images/val', save=True, conf=0.25)
    print(f"추론 결과 저장: {{best_model.predictor.save_dir}}")

if __name__ == "__main__":
    # ultralytics 설치 필요: pip install ultralytics
    main()
'''
        
        # 스크립트 저장
        script_path = self.target_path / "train_yolo.py"
        with open(script_path, 'w', encoding='utf-8') as f:
            f.write(script_content)
        
        # 요구사항 파일 생성
        requirements = """ultralytics
torch
torchvision
opencv-python
numpy
pyyaml
matplotlib
"""
        
        req_path = self.target_path / "requirements.txt"
        with open(req_path, 'w') as f:
            f.write(requirements.strip())
        
        logger.info(f"학습 스크립트 생성: {script_path}")
        logger.info(f"요구사항 파일 생성: {req_path}")

def analyze_dataset_structure(source_path: str):
    """데이터셋 구조 분석"""
    source_path = Path(source_path)
    
    print(f"\\n=== 데이터셋 구조 분석: {source_path} ===")
    
    # JSON 파일 찾기
    json_files = list(source_path.rglob("*.json"))
    print(f"JSON 파일: {len(json_files)}개")
    
    if json_files:
        # 처음 몇 개 파일 경로 출력
        for json_file in json_files[:3]:
            try:
                rel_path = json_file.relative_to(source_path)
                print(f"  - {rel_path}")
            except:
                print(f"  - {json_file}")
        
        if len(json_files) > 3:
            print(f"  ... 그 외 {len(json_files) - 3}개")
    
    # 이미지 파일 찾기
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
    image_files = []
    for ext in image_extensions:
        image_files.extend(list(source_path.rglob(f"*{ext}")))
    
    print(f"이미지 파일: {len(image_files)}개")
    
    # JSON 샘플 분석
    if json_files:
        print(f"\\n=== JSON 구조 샘플 ({json_files[0].name}) ===")
        try:
            with open(json_files[0], 'r', encoding='utf-8') as f:
                sample_data = json.load(f)
            
            if isinstance(sample_data, dict):
                print("최상위 키:", list(sample_data.keys()))
                
                # COCO 형식인지 확인
                if all(key in sample_data for key in ['images', 'annotations', 'categories']):
                    print("📋 COCO 형식으로 감지됨")
                    print(f"  - 이미지 수: {len(sample_data.get('images', []))}")
                    print(f"  - 어노테이션 수: {len(sample_data.get('annotations', []))}")
                    print(f"  - 카테고리 수: {len(sample_data.get('categories', []))}")
                    
                    # 카테고리 정보 출력
                    categories = sample_data.get('categories', [])
                    if categories:
                        print("  - 카테고리:")
                        for cat in categories[:5]:  # 처음 5개만
                            print(f"    {cat.get('id')}: {cat.get('name', 'unnamed')}")
                        if len(categories) > 5:
                            print(f"    ... 그 외 {len(categories) - 5}개")
                else:
                    print("📋 커스텀 형식으로 감지됨")
                    
                # 각 키의 상세 정보
                for key, value in sample_data.items():
                    if isinstance(value, list):
                        print(f"  {key}: 리스트 (길이: {len(value)})")
                        if value and isinstance(value[0], dict):
                            print(f"    첫 번째 항목 키: {list(value[0].keys())}")
                    elif isinstance(value, dict):
                        print(f"  {key}: 딕셔너리 (키 수: {len(value)})")
                    else:
                        print(f"  {key}: {type(value).__name__}")
            
            elif isinstance(sample_data, list):
                print(f"리스트 구조 (길이: {len(sample_data)})")
                if sample_data and isinstance(sample_data[0], dict):
                    print("첫 번째 항목 키:", list(sample_data[0].keys()))
                    
        except Exception as e:
            print(f"JSON 분석 실패: {e}")

def main():
    print("=== AI Hub → YOLO 변환기 ===")
    
    # 소스 경로 입력
    source_path = input("\\nAI Hub 원본 데이터 경로: ").strip()
    if not source_path:
        print("경로가 필요합니다.")
        return
    
    if not Path(source_path).exists():
        print(f"경로가 존재하지 않습니다: {source_path}")
        return
    
    # 구조 분석
    analyze_dataset_structure(source_path)
    
    # 타겟 경로 입력  
    target_path = input("\\nYOLO 데이터 저장 경로: ").strip()
    if not target_path:
        target_path = str(Path(source_path).parent / "yolo_dataset")
        print(f"기본값 사용: {target_path}")
    
    # 변환 옵션 설정
    print("\\n=== 변환 옵션 설정 ===")
    image_key = input("이미지 파일명 키 (기본값: file_name): ").strip() or "file_name"
    bbox_key = input("바운딩박스 키 (기본값: bbox): ").strip() or "bbox"
    category_key = input("카테고리 키 (기본값: category_id): ").strip() or "category_id"
    
    train_ratio = input("훈련 데이터 비율 (기본값: 0.8): ").strip()
    try:
        train_ratio = float(train_ratio) if train_ratio else 0.8
    except:
        train_ratio = 0.8
    
    # 변환 실행
    print(f"\\n=== 변환 시작 ===")
    converter = AIHubToYOLO(source_path, target_path)
    
    success = converter.convert(
        image_key=image_key,
        bbox_key=bbox_key, 
        category_key=category_key,
        train_ratio=train_ratio
    )
    
    if success:
        print(f"\\n🎉 변환 성공!")
        print(f"\\n📁 생성된 파일:")
        print(f"  - 데이터셋: {target_path}")
        print(f"  - YAML 설정: {target_path}/dataset.yaml")
        print(f"  - 학습 스크립트: {target_path}/train_yolo.py")
        print(f"  - 요구사항: {target_path}/requirements.txt")
        
        print(f"\\n🚀 학습 시작 방법:")
        print(f"  cd {target_path}")
        print(f"  pip install -r requirements.txt")
        print(f"  python train_yolo.py")
    else:
        print("❌ 변환 실패")

if __name__ == "__main__":
    main()