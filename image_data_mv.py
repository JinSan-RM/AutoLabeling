#!/usr/bin/env python3
"""
폴더에서 이미지 파일들을 찾아서 다른 폴더로 복사하는 도구
"""

import shutil
from pathlib import Path
import logging

# 로깅 설정
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

# =============================================================================
# 🎯 설정: 여기서 경로를 수정하세요!
# =============================================================================

# 입력 폴더 (이미지를 찾을 폴더)
SOURCE_FOLDER = r"/volume1/AI_HUB/307.생활폐기물_데이터_활용ㆍ환류/01-1.정식개방데이터/Training/01.원천데이터"

# 출력 폴더 (이미지를 복사할 폴더)
TARGET_FOLDER = r"/volume1/AI_HUB/307.생활폐기물_데이터_활용ㆍ환류/dataset/train/images"

# 복사할 이미지 확장자들
IMAGE_EXTENSIONS = ['.jpg']

# 하위 폴더도 검색할지 여부 (True: 재귀 검색, False: 현재 폴더만)
RECURSIVE_SEARCH = True

# 파일명 중복 시 처리 방법
# "skip": 건너뛰기, "overwrite": 덮어쓰기, "rename": 이름 변경
DUPLICATE_HANDLING = "overwrite"

# =============================================================================

def find_images(source_folder, recursive=True):
    """폴더에서 이미지 파일들 찾기 (최적화 버전)"""
    
    source_path = Path(source_folder)
    
    if not source_path.exists():
        logger.error(f"소스 폴더가 존재하지 않습니다: {source_folder}")
        return []
    
    logger.info(f"이미지 검색 시작: {source_folder}")
    logger.info(f"재귀 검색: {'예' if recursive else '아니오'}")
    
    image_files = []
    processed_folders = 0
    
    # 각 확장자별로 파일 검색
    for i, ext in enumerate(IMAGE_EXTENSIONS):
        logger.info(f"[{i+1}/{len(IMAGE_EXTENSIONS)}] '{ext}' 파일 검색 중...")
        
        try:
            if recursive:
                found_files = list(source_path.rglob(f"*{ext}"))
                # 대문자 확장자도 검색 (별도로)
                found_files.extend(list(source_path.rglob(f"*{ext.upper()}")))
            else:
                found_files = list(source_path.glob(f"*{ext}"))
                found_files.extend(list(source_path.glob(f"*{ext.upper()}")))
            
            logger.info(f"  → '{ext}' 파일 {len(found_files)}개 발견")
            image_files.extend(found_files)
            
        except Exception as e:
            logger.error(f"'{ext}' 검색 중 오류: {e}")
            continue
    
    # 중복 제거
    original_count = len(image_files)
    image_files = list(set(image_files))
    deduplicated_count = len(image_files)
    
    if original_count != deduplicated_count:
        logger.info(f"중복 제거: {original_count} → {deduplicated_count}개")
    
    logger.info(f"✅ 총 발견된 이미지 파일: {len(image_files)}개")
    
    # 파일 목록 일부 출력 (처음 5개만)
    if image_files:
        logger.info("📋 발견된 파일 예시:")
        for i, file_path in enumerate(image_files[:5]):
            try:
                # 상대 경로로 표시 (너무 긴 경로 방지)
                rel_path = file_path.relative_to(source_path)
                logger.info(f"  {i+1}. {rel_path}")
            except:
                logger.info(f"  {i+1}. {file_path.name}")
        
        if len(image_files) > 5:
            logger.info(f"  ... 그 외 {len(image_files) - 5}개")
    
    return image_files

def copy_images(image_files, target_folder, duplicate_handling="rename"):
    """이미지 파일들을 타겟 폴더로 복사"""
    
    target_path = Path(target_folder)
    
    # 타겟 폴더 생성
    target_path.mkdir(parents=True, exist_ok=True)
    logger.info(f"타겟 폴더: {target_folder}")
    
    copied_count = 0
    skipped_count = 0
    error_count = 0
    
    for i, source_file in enumerate(image_files):
        try:
            original_name = source_file.name
            target_file = target_path / original_name
            
            # 중복 파일 처리
            if target_file.exists():
                if duplicate_handling == "skip":
                    logger.info(f"건너뛰기: {original_name} (이미 존재)")
                    skipped_count += 1
                    continue
                elif duplicate_handling == "overwrite":
                    logger.info(f"덮어쓰기: {original_name}")
                elif duplicate_handling == "rename":
                    # 파일명 변경 (번호 추가)
                    stem = source_file.stem
                    suffix = source_file.suffix
                    counter = 1
                    
                    while target_file.exists():
                        new_name = f"{stem}_{counter:03d}{suffix}"
                        target_file = target_path / new_name
                        counter += 1
                    
                    logger.info(f"이름 변경: {original_name} -> {target_file.name}")
            
            # 파일 복사
            shutil.copy2(source_file, target_file)
            copied_count += 1
            
            # 진행상황 표시 (100개마다)
            if (i + 1) % 100 == 0:
                logger.info(f"복사 진행: {i + 1}/{len(image_files)} ({copied_count}개 성공)")
        
        except Exception as e:
            logger.error(f"복사 실패 {source_file.name}: {e}")
            error_count += 1
            continue
    
    # 결과 요약
    logger.info(f"✅ 복사 완료!")
    logger.info(f"- 성공: {copied_count}개")
    logger.info(f"- 건너뛰기: {skipped_count}개")
    logger.info(f"- 실패: {error_count}개")
    logger.info(f"- 총 처리: {len(image_files)}개")
    
    return copied_count

def get_folder_size_info(folder_path):
    """폴더 크기 정보 확인 (간단 버전)"""
    folder = Path(folder_path)
    
    if not folder.exists():
        return "폴더 없음"
    
    try:
        # 네트워크 드라이브에서는 크기 계산 건너뛰기
        if str(folder).startswith(('Z:', 'Y:', 'X:')):
            return "네트워크 드라이브 (크기 계산 생략)"
        
        # 로컬 드라이브만 크기 계산 (제한적으로)
        file_count = 0
        for file_path in folder.iterdir():
            if file_path.is_file():
                file_count += 1
                if file_count > 1000:  # 1000개 넘으면 중단
                    return f"{file_count}+ 개 파일 (계산 제한)"
        
        return f"약 {file_count}개 파일"
    
    except Exception as e:
        return f"정보 확인 불가"

def main():
    print("=== 이미지 파일 복사 도구 ===")
    print(f"📂 소스: {SOURCE_FOLDER}")
    print(f"📂 타겟: {TARGET_FOLDER}")
    print(f"🔍 확장자: {IMAGE_EXTENSIONS}")
    print(f"🔄 재귀 검색: {'예' if RECURSIVE_SEARCH else '아니오'}")
    print(f"⚙️ 중복 처리: {DUPLICATE_HANDLING}")
    
    # 소스 폴더 확인
    if not Path(SOURCE_FOLDER).exists():
        print(f"❌ 소스 폴더가 존재하지 않습니다: {SOURCE_FOLDER}")
        return
    
    print(f"📊 소스 폴더 접근 가능 ✅")
    
    # 이미지 파일 검색
    print(f"\n🔍 이미지 파일 검색 시작...")
    image_files = find_images(SOURCE_FOLDER, RECURSIVE_SEARCH)
    
    if not image_files:
        print("❌ 이미지 파일을 찾을 수 없습니다")
        return
    
    # 사용자 확인
    print(f"\n📋 {len(image_files)}개 이미지를 복사하시겠습니까?")
    # response = input("계속하려면 'y' 또는 'yes'를 입력하세요: ").lower().strip()
    
    # if response not in ['y', 'yes']:
    #     print("❌ 작업이 취소되었습니다")
    #     return
    
    # 이미지 복사 실행
    print(f"\n📤 이미지 복사 시작...")
    copied_count = copy_images(image_files, TARGET_FOLDER, DUPLICATE_HANDLING)
    
    if copied_count > 0:
        print(f"\n🎉 이미지 복사 완료!")
        print(f"📁 복사된 위치: {TARGET_FOLDER}")
        print(f"📊 복사된 파일: {copied_count}개")
    else:
        print("❌ 복사된 파일이 없습니다")

# 빠른 테스트 함수
def quick_test():
    """빠른 테스트 (처음 5개 파일만)"""
    print("=== 빠른 테스트 모드 ===")
    
    # 이미지 파일 검색
    image_files = find_images(SOURCE_FOLDER, RECURSIVE_SEARCH)
    
    if not image_files:
        print("❌ 이미지 파일을 찾을 수 없습니다")
        return
    
    # 처음 5개만 테스트
    test_files = image_files[:5]
    print(f"🧪 테스트: 처음 {len(test_files)}개 파일만 복사")
    
    # 테스트용 폴더
    test_folder = Path(TARGET_FOLDER) / "test"
    
    copied_count = copy_images(test_files, test_folder, DUPLICATE_HANDLING)
    
    if copied_count > 0:
        print(f"✅ 테스트 완료! {test_folder}에서 확인하세요")
    else:
        print("❌ 테스트 실패")

if __name__ == "__main__":
    # 백그라운드 실행 감지
    import os
    if not os.isatty(0):  # stdin이 터미널이 아닌 경우
        main()  # 자동으로 전체 실행
    else:
        # 기존 코드
        mode = input("실행 모드를 선택하세요 (1: 전체 실행, 2: 테스트 5개): ").strip()
        if mode == "2":
            quick_test()
        else:
            main()