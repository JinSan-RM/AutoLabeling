#!/usr/bin/env python3
"""
폐기물 데이터 라벨만 YOLO 형식으로 변환하는 도구 (이미지 처리 없음)
"""

import json
from pathlib import Path
import logging
import yaml

# 로깅 설정
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class LabelOnlyConverter:
    """라벨만 처리하는 YOLO 변환기"""
    
    def __init__(self, json_folder_path: str, output_folder_path: str):
        # 입력 경로 (JSON 라벨 폴더)
        self.json_folder = Path(json_folder_path)
        
        # 출력 경로 (YOLO 라벨 저장)
        self.output_folder = Path(output_folder_path)
        self.output_folder.mkdir(parents=True, exist_ok=True)
        
        self.class_names = set()
        self.class_to_id = {}
    
    def convert_labels(self):
        """JSON 라벨을 YOLO 형식으로 변환"""
        logger.info("=== 라벨 변환 시작 ===")
        logger.info(f"입력 폴더: {self.json_folder}")
        logger.info(f"출력 폴더: {self.output_folder}")
        
        # JSON 파일들 찾기
        json_files = list(self.json_folder.rglob("*.json"))
        
        if not json_files:
            logger.error("JSON 파일을 찾을 수 없습니다")
            return False
        
        logger.info(f"처리할 JSON 파일: {len(json_files)}개")
        
        # 1단계: 모든 JSON 파일을 읽어서 클래스 정보 수집
        all_label_data = []
        
        for json_file in json_files:
            try:
                with open(json_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                # 라벨 데이터 추출
                label_data = self._extract_label_data(data, json_file.name)
                if label_data:
                    all_label_data.append(label_data)
                    
            except Exception as e:
                logger.error(f"JSON 파일 읽기 실패 {json_file.name}: {e}")
                continue
        
        if not all_label_data:
            logger.error("처리할 라벨 데이터가 없습니다")
            return False
        
        # 2단계: 클래스 ID 매핑 생성
        self.class_names = sorted(self.class_names)
        self.class_to_id = {name: i for i, name in enumerate(self.class_names)}
        
        logger.info(f"발견된 클래스: {self.class_names}")
        
        # 3단계: YOLO 라벨 파일 생성
        success_count = 0
        
        for label_data in all_label_data:
            try:
                self._save_yolo_label(label_data)
                success_count += 1
                
                if success_count % 100 == 0:
                    logger.info(f"변환 완료: {success_count}개")
                    
            except Exception as e:
                logger.error(f"라벨 저장 실패 {label_data['filename']}: {e}")
                continue
        
        # 4단계: 클래스 정보 파일들 생성
        self._save_class_info()
        
        logger.info(f"✅ 라벨 변환 완료!")
        logger.info(f"- 변환된 파일: {success_count}개")
        logger.info(f"- 클래스 수: {len(self.class_names)}개")
        logger.info(f"- 저장 위치: {self.output_folder}")
        
        return success_count > 0
    
    def _extract_label_data(self, json_data: dict, json_filename: str):
        """JSON에서 라벨 데이터 추출"""
        
        # 이미지 파일명 추출
        image_filename = json_data.get('Image', '')
        if not image_filename:
            logger.warning(f"Image 키가 없음: {json_filename}")
            return None
        
        # 이미지 해상도 정보 추출
        info = json_data.get('Info', {})
        resolution = info.get('RESOLUTION', '')
        
        img_width, img_height = 0, 0
        if resolution and '/' in resolution:
            try:
                width_str, height_str = resolution.split('/')
                img_width = int(width_str)
                img_height = int(height_str)
            except:
                logger.warning(f"해상도 정보 파싱 실패: {resolution}")
                return None
        else:
            logger.warning(f"해상도 정보 없음: {json_filename}")
            return None
        
        # 객체 정보 추출
        objects = json_data.get('objects', [])
        if not objects:
            logger.warning(f"객체 정보 없음: {json_filename}")
            return None
        
        # YOLO 어노테이션 변환
        yolo_annotations = []
        
        for obj in objects:
            if not isinstance(obj, dict):
                continue
            
            # 클래스 정보
            class_name = obj.get('class_name', '')
            if not class_name:
                continue
            
            # 바운딩박스만 처리
            if obj.get('annotation_type') != 'box':
                continue
            
            # 좌표 정보
            annotation = obj.get('annotation', {})
            coord = annotation.get('coord', {})
            
            if not coord:
                continue
            
            x = coord.get('x', 0)
            y = coord.get('y', 0)
            width = coord.get('width', 0)
            height = coord.get('height', 0)
            
            if width <= 0 or height <= 0:
                continue
            
            # 클래스명 수집
            self.class_names.add(class_name)
            
            # YOLO 형식으로 변환
            x_center = (x + width / 2) / img_width
            y_center = (y + height / 2) / img_height
            norm_width = width / img_width
            norm_height = height / img_height
            
            # 범위 체크 (0~1)
            if (0 <= x_center <= 1 and 0 <= y_center <= 1 and 
                0 < norm_width <= 1 and 0 < norm_height <= 1):
                
                yolo_annotations.append({
                    'class_name': class_name,
                    'bbox': [x_center, y_center, norm_width, norm_height]
                })
            else:
                logger.warning(f"범위 초과 좌표 무시: {class_name} in {json_filename}")
        
        if not yolo_annotations:
            logger.warning(f"유효한 어노테이션 없음: {json_filename}")
            return None
        
        return {
            'image_filename': image_filename,
            'json_filename': json_filename,
            'annotations': yolo_annotations,
            'width': img_width,
            'height': img_height
        }
    
    def _save_yolo_label(self, label_data: dict):
        """YOLO 라벨 파일 저장"""
        
        # 이미지 파일명에서 확장자 제거하고 .txt로 변경
        image_filename = label_data['image_filename']
        label_filename = Path(image_filename).stem + '.txt'
        label_path = self.output_folder / label_filename
        
        # YOLO 라벨 파일 작성
        with open(label_path, 'w') as f:
            for ann in label_data['annotations']:
                class_name = ann['class_name']
                class_id = self.class_to_id[class_name]
                bbox = ann['bbox']
                
                # YOLO 형식: class_id x_center y_center width height
                f.write(f"{class_id} {bbox[0]:.6f} {bbox[1]:.6f} {bbox[2]:.6f} {bbox[3]:.6f}\n")
    
    def _save_class_info(self):
        """클래스 정보 파일들 저장"""
        
        # classes.txt - 클래스 목록 (순서대로)
        classes_file = self.output_folder / "classes.txt"
        with open(classes_file, 'w', encoding='utf-8') as f:
            for class_name in self.class_names:
                f.write(f"{class_name}\n")
        
        # class_mapping.txt - ID와 클래스명 매핑
        mapping_file = self.output_folder / "class_mapping.txt"
        with open(mapping_file, 'w', encoding='utf-8') as f:
            f.write("# YOLO Class ID Mapping\n")
            for class_name, class_id in self.class_to_id.items():
                f.write(f"{class_id}: {class_name}\n")
        
        # dataset_info.yaml - YOLO 설정 파일
        config = {
            'nc': len(self.class_names),
            'names': self.class_names,
            'description': '폐기물 데이터셋 클래스 정보'
        }
        
        yaml_file = self.output_folder / "dataset_info.yaml"
        with open(yaml_file, 'w', encoding='utf-8') as f:
            yaml.dump(config, f, default_flow_style=False, allow_unicode=True)
        
        logger.info(f"클래스 정보 파일 생성:")
        logger.info(f"  - {classes_file}")
        logger.info(f"  - {mapping_file}")
        logger.info(f"  - {yaml_file}")

def main():
    print("=== 라벨만 처리하는 YOLO 변환기 ===")
    
    # =================================================================
    # 🎯 여기서 경로를 수정하세요!
    # =================================================================
    
    # JSON 라벨 폴더 경로
    JSON_FOLDER = r"Z:\307.생활폐기물_데이터_활용ㆍ환류\01-1.정식개방데이터\Validation\02.라벨링데이터"
    
    # YOLO 라벨 출력 폴더 경로
    OUTPUT_FOLDER = r"Z:\dataset\val\labels"
    
    # =================================================================
    
    print(f"📂 JSON 라벨 폴더: {JSON_FOLDER}")
    print(f"📂 YOLO 라벨 출력: {OUTPUT_FOLDER}")
    
    # 경로 확인
    if not Path(JSON_FOLDER).exists():
        print(f"❌ JSON 폴더가 존재하지 않습니다: {JSON_FOLDER}")
        return
    
    # 변환기 생성 및 실행
    converter = LabelOnlyConverter(JSON_FOLDER, OUTPUT_FOLDER)
    
    if converter.convert_labels():
        print(f"\n🎉 변환 성공!")
        print(f"\n📁 결과 파일들:")
        print(f"  {OUTPUT_FOLDER}\\")
        print(f"  ├── *.txt                  ← YOLO 라벨 파일들")
        print(f"  ├── classes.txt            ← 클래스 목록")
        print(f"  ├── class_mapping.txt      ← 클래스 ID 매핑")
        print(f"  └── dataset_info.yaml      ← 데이터셋 정보")
        
        print(f"\n💡 사용법:")
        print(f"  - 이미지는 원본 폴더에서 그대로 사용")
        print(f"  - 라벨은 {OUTPUT_FOLDER}에서 사용")
        print(f"  - 이미지와 라벨 파일명이 동일해야 함 (확장자만 다름)")
    else:
        print("❌ 변환 실패")

if __name__ == "__main__":
    main()