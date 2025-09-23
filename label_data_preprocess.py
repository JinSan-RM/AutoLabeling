#!/usr/bin/env python3
"""
폐기물 JSON 라벨을 YOLO .txt 형식으로 변환
"""

import json
from pathlib import Path
import logging

# 로깅 설정
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

# =============================================================================
# 🎯 설정: 여기서 경로를 수정하세요!
# =============================================================================

# 입력 경로 (JSON 라벨 폴더)
INPUT_JSON_FOLDER = r"/volume1/AI_HUB/307.생활폐기물_데이터_활용ㆍ환류/01-1.정식개방데이터/Training/02.라벨링데이터"

# 출력 경로 (YOLO .txt 라벨 저장할 폴더)
OUTPUT_TXT_FOLDER = r"/volume1/AI_HUB/307.생활폐기물_데이터_활용ㆍ환류/dataset/train/labels"

# 테스트 모드: 특정 파일만 처리하려면 파일명 입력 (확장자 제외)
TEST_FILE = ""  # 전체 처리하려면 ""로 설정

# =============================================================================

def convert_json_to_yolo(json_data, json_filename):
    """JSON 데이터를 YOLO 형식으로 변환"""
    
    # 이미지 파일명 추출
    image_filename = json_data.get('Image', '')
    if not image_filename:
        logger.warning(f"Image 키 없음: {json_filename}")
        return None
    
    # 이미지 크기 정보 추출
    info = json_data.get('Info', {})
    resolution = info.get('RESOLUTION', '')
    
    if not resolution or '/' not in resolution:
        logger.warning(f"해상도 정보 없음: {json_filename}")
        return None
    
    try:
        width_str, height_str = resolution.split('/')
        img_width = int(width_str)
        img_height = int(height_str)
    except:
        logger.warning(f"해상도 파싱 실패: {resolution}")
        return None
    
    # 객체 정보 추출
    objects = json_data.get('objects', [])
    if not objects:
        logger.warning(f"객체 없음: {json_filename}")
        return None
    
    # 클래스 정보 수집 및 YOLO 좌표 변환
    yolo_lines = []
    class_names = set()
    
    for obj in objects:
        # 클래스명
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
        
        # YOLO 형식으로 변환 (pixel → normalized)
        x_center = (x + width / 2) / img_width
        y_center = (y + height / 2) / img_height
        norm_width = width / img_width
        norm_height = height / img_height
        
        # 범위 체크 (0~1)
        if not (0 <= x_center <= 1 and 0 <= y_center <= 1 and 
                0 < norm_width <= 1 and 0 < norm_height <= 1):
            logger.warning(f"범위 초과 좌표 무시: {class_name} in {json_filename}")
            continue
        
        class_names.add(class_name)
        yolo_lines.append({
            'class_name': class_name,
            'bbox': [x_center, y_center, norm_width, norm_height]
        })
    
    if not yolo_lines:
        logger.warning(f"유효한 객체 없음: {json_filename}")
        return None
    
    return {
        'image_filename': image_filename,
        'yolo_lines': yolo_lines,
        'class_names': class_names,
        'width': img_width,
        'height': img_height
    }

def save_yolo_txt(label_data, output_folder, class_to_id):
    """YOLO .txt 파일 저장"""
    
    # 출력 파일명 (이미지명에서 확장자만 .txt로 변경)
    image_filename = label_data['image_filename']
    txt_filename = Path(image_filename).stem + '.txt'
    output_path = Path(output_folder) / txt_filename
    
    # .txt 파일 작성
    with open(output_path, 'w') as f:
        for line_data in label_data['yolo_lines']:
            class_name = line_data['class_name']
            class_id = class_to_id[class_name]
            bbox = line_data['bbox']
            
            # YOLO 형식: class_id x_center y_center width height
            f.write(f"{class_id} {bbox[0]:.6f} {bbox[1]:.6f} {bbox[2]:.6f} {bbox[3]:.6f}\n")
    
    logger.info(f"✅ 저장: {output_path}")
    return output_path

def process_single_file(json_folder, output_folder, filename):
    """단일 파일 처리 (테스트용)"""
    logger.info(f"=== 단일 파일 테스트: {filename} ===")
    
    # JSON 파일 경로
    json_path = Path(json_folder) / f"{filename}.json"
    
    if not json_path.exists():
        logger.error(f"JSON 파일 없음: {json_path}")
        return False
    
    # 출력 폴더 생성
    Path(output_folder).mkdir(parents=True, exist_ok=True)
    
    try:
        # JSON 읽기
        with open(json_path, 'r', encoding='utf-8') as f:
            json_data = json.load(f)
        
        logger.info(f"JSON 읽기 성공: {json_path}")
        logger.info(f"JSON 키: {list(json_data.keys())}")
        
        # 변환
        label_data = convert_json_to_yolo(json_data, json_path.name)
        
        if not label_data:
            logger.error("변환 실패")
            return False
        
        logger.info(f"변환 성공:")
        logger.info(f"  이미지: {label_data['image_filename']}")
        logger.info(f"  크기: {label_data['width']}x{label_data['height']}")
        logger.info(f"  객체 수: {len(label_data['yolo_lines'])}개")
        
        # 클래스 ID 매핑 생성
        class_names = sorted(label_data['class_names'])
        class_to_id = {name: i for i, name in enumerate(class_names)}
        
        logger.info(f"클래스 매핑: {class_to_id}")
        
        # 각 객체 정보 출력
        for i, line_data in enumerate(label_data['yolo_lines']):
            class_name = line_data['class_name']
            bbox = line_data['bbox']
            class_id = class_to_id[class_name]
            logger.info(f"  객체 {i+1}: {class_name}(id:{class_id}) -> {bbox}")
        
        # .txt 파일 저장
        output_path = save_yolo_txt(label_data, output_folder, class_to_id)
        
        # 생성된 파일 내용 확인
        with open(output_path, 'r') as f:
            content = f.read().strip()
        
        logger.info(f"📄 생성된 .txt 파일 내용:")
        for i, line in enumerate(content.split('\n'), 1):
            logger.info(f"  라인 {i}: {line}")
        
        return True
        
    except Exception as e:
        logger.error(f"처리 중 오류: {e}")
        return False

def process_all_files(json_folder, output_folder):
    """모든 파일 처리"""
    logger.info("=== 전체 파일 처리 시작 ===")
    
    # JSON 파일들 찾기
    json_files = list(Path(json_folder).rglob("*.json"))
    
    if not json_files:
        logger.error("JSON 파일을 찾을 수 없습니다")
        return False
    
    logger.info(f"처리할 JSON 파일: {len(json_files)}개")
    
    # 출력 폴더 생성
    Path(output_folder).mkdir(parents=True, exist_ok=True)
    
    # 1단계: 모든 클래스 이름 수집
    all_class_names = set()
    valid_data = []
    
    for i, json_file in enumerate(json_files):
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                json_data = json.load(f)
            
            label_data = convert_json_to_yolo(json_data, json_file.name)
            
            if label_data:
                valid_data.append(label_data)
                all_class_names.update(label_data['class_names'])
            
            # 진행상황 (1000개마다)
            if (i + 1) % 1000 == 0:
                logger.info(f"진행: {i + 1}/{len(json_files)} ({len(valid_data)}개 성공)")
                
        except Exception as e:
            logger.error(f"파일 읽기 실패 {json_file.name}: {e}")
            continue
    
    # 2단계: 클래스 ID 매핑 생성
    class_names = sorted(all_class_names)
    class_to_id = {name: i for i, name in enumerate(class_names)}
    
    logger.info(f"전체 클래스 {len(class_names)}개: {class_names}")
    
    # 3단계: .txt 파일들 저장
    success_count = 0
    
    for label_data in valid_data:
        try:
            save_yolo_txt(label_data, output_folder, class_to_id)
            success_count += 1
            
            if success_count % 100 == 0:
                logger.info(f"저장 완료: {success_count}개")
                
        except Exception as e:
            logger.error(f"저장 실패: {e}")
            continue
    
    # 4단계: 클래스 정보 파일 저장
    save_class_info(output_folder, class_names, class_to_id)
    
    logger.info(f"✅ 전체 처리 완료!")
    logger.info(f"- 성공: {success_count}개")
    logger.info(f"- 클래스: {len(class_names)}개")
    
    return success_count > 0

def save_class_info(output_folder, class_names, class_to_id):
    """클래스 정보 파일들 저장"""
    
    output_path = Path(output_folder)
    
    # classes.txt
    with open(output_path / "classes.txt", 'w', encoding='utf-8') as f:
        for name in class_names:
            f.write(f"{name}\n")
    
    # class_mapping.txt
    with open(output_path / "class_mapping.txt", 'w', encoding='utf-8') as f:
        f.write("# Class ID Mapping\n")
        for name, id in class_to_id.items():
            f.write(f"{id}: {name}\n")
    
    logger.info(f"클래스 정보 파일 저장 완료")

def main():
    print("=== 폐기물 JSON → YOLO TXT 변환기 ===")
    print(f"📂 입력: {INPUT_JSON_FOLDER}")
    print(f"📂 출력: {OUTPUT_TXT_FOLDER}")
    
    if TEST_FILE:
        print(f"🔍 테스트 모드: {TEST_FILE}")
    
    # 입력 폴더 확인
    if not Path(INPUT_JSON_FOLDER).exists():
        print(f"❌ 입력 폴더가 없습니다: {INPUT_JSON_FOLDER}")
        return
    
    if TEST_FILE:
        # 테스트 모드
        success = process_single_file(INPUT_JSON_FOLDER, OUTPUT_TXT_FOLDER, TEST_FILE)
        if success:
            print(f"\n🎉 테스트 성공! {TEST_FILE}.txt 생성됨")
        else:
            print(f"\n❌ 테스트 실패")
    else:
        # 전체 처리 모드
        success = process_all_files(INPUT_JSON_FOLDER, OUTPUT_TXT_FOLDER)
        if success:
            print(f"\n🎉 전체 변환 성공!")
            print(f"📁 결과: {OUTPUT_TXT_FOLDER}")
        else:
            print(f"\n❌ 변환 실패")

if __name__ == "__main__":
    main()