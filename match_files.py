import os
import shutil
import glob
from pathlib import Path

def match_images_labels(images_dir, labels_dir, output_dir):
    """
    이미지와 라벨 파일이 매칭되는 것들만 따로 저장
    
    Args:
        images_dir (str): 이미지 파일들이 있는 디렉토리
        labels_dir (str): 라벨 파일들이 있는 디렉토리  
        output_dir (str): 매칭된 파일들을 저장할 기본 디렉토리
    """
    
    # 출력 디렉토리 생성
    match_images_dir = os.path.join(output_dir, "match_images")
    match_labels_dir = os.path.join(output_dir, "match_labels")
    
    os.makedirs(match_images_dir, exist_ok=True)
    os.makedirs(match_labels_dir, exist_ok=True)
    
    # 지원하는 이미지 확장자
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif']
    
    # 이미지 파일 목록 가져오기
    image_files = []
    for ext in image_extensions:
        image_files.extend(glob.glob(os.path.join(images_dir, f"*{ext}")))
        image_files.extend(glob.glob(os.path.join(images_dir, f"*{ext.upper()}")))
    
    # 라벨 파일 목록 가져오기
    label_files = glob.glob(os.path.join(labels_dir, "*.txt"))
    
    print(f"이미지 파일 수: {len(image_files)}")
    print(f"라벨 파일 수: {len(label_files)}")
    print("-" * 50)
    
    # 라벨 파일명(확장자 제외) 집합 만들기
    label_basenames = set()
    for label_file in label_files:
        basename = os.path.splitext(os.path.basename(label_file))[0]
        label_basenames.add(basename)
    
    matched_count = 0
    unmatched_images = []
    unmatched_labels = []
    
    # 이미지 파일들 확인하고 매칭되는 것들 복사
    for image_file in image_files:
        image_basename = os.path.splitext(os.path.basename(image_file))[0]
        
        if image_basename in label_basenames:
            # 매칭되는 이미지 복사
            dst_image = os.path.join(match_images_dir, os.path.basename(image_file))
            shutil.copy2(image_file, dst_image)
            
            # 매칭되는 라벨 복사
            label_file = os.path.join(labels_dir, f"{image_basename}.txt")
            if os.path.exists(label_file):
                dst_label = os.path.join(match_labels_dir, f"{image_basename}.txt")
                shutil.copy2(label_file, dst_label)
                
                matched_count += 1
                print(f"매칭됨: {image_basename}")
            else:
                unmatched_images.append(image_basename)
        else:
            unmatched_images.append(image_basename)
    
    # 매칭되지 않은 라벨 파일들 찾기
    image_basenames = set()
    for image_file in image_files:
        basename = os.path.splitext(os.path.basename(image_file))[0]
        image_basenames.add(basename)
    
    for label_file in label_files:
        label_basename = os.path.splitext(os.path.basename(label_file))[0]
        if label_basename not in image_basenames:
            unmatched_labels.append(label_basename)
    
    # 결과 출력
    print("\n" + "="*50)
    print("매칭 완료!")
    print(f"총 매칭된 파일 쌍: {matched_count}")
    print(f"매칭되지 않은 이미지: {len(unmatched_images)}")
    print(f"매칭되지 않은 라벨: {len(unmatched_labels)}")
    print(f"\n매칭된 이미지 저장 위치: {match_images_dir}")
    print(f"매칭된 라벨 저장 위치: {match_labels_dir}")
    
    # 매칭되지 않은 파일들 상세 정보
    if unmatched_images:
        print(f"\n매칭되지 않은 이미지 파일들 (처음 10개):")
        for img in unmatched_images[:10]:
            print(f"  - {img}")
        if len(unmatched_images) > 10:
            print(f"  ... 외 {len(unmatched_images)-10}개")
    
    if unmatched_labels:
        print(f"\n매칭되지 않은 라벨 파일들 (처음 10개):")
        for lbl in unmatched_labels[:10]:
            print(f"  - {lbl}")
        if len(unmatched_labels) > 10:
            print(f"  ... 외 {len(unmatched_labels)-10}개")
    
    return matched_count, len(unmatched_images), len(unmatched_labels)

def save_unmatched_list(images_dir, labels_dir, output_dir):
    """매칭되지 않은 파일들의 목록을 텍스트 파일로 저장"""
    
    # 지원하는 이미지 확장자
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif']
    
    # 이미지 파일 목록 가져오기
    image_files = []
    for ext in image_extensions:
        image_files.extend(glob.glob(os.path.join(images_dir, f"*{ext}")))
        image_files.extend(glob.glob(os.path.join(images_dir, f"*{ext.upper()}")))
    
    # 라벨 파일 목록 가져오기
    label_files = glob.glob(os.path.join(labels_dir, "*.txt"))
    
    # 베이스네임 집합 만들기
    image_basenames = set()
    label_basenames = set()
    
    for image_file in image_files:
        basename = os.path.splitext(os.path.basename(image_file))[0]
        image_basenames.add(basename)
    
    for label_file in label_files:
        basename = os.path.splitext(os.path.basename(label_file))[0]
        label_basenames.add(basename)
    
    # 매칭되지 않은 파일들 찾기
    unmatched_images = image_basenames - label_basenames
    unmatched_labels = label_basenames - image_basenames
    
    # 텍스트 파일로 저장
    with open(os.path.join(output_dir, "unmatched_images.txt"), 'w') as f:
        f.write("매칭되지 않은 이미지 파일들:\n")
        f.write("="*40 + "\n")
        for img in sorted(unmatched_images):
            f.write(f"{img}\n")
    
    with open(os.path.join(output_dir, "unmatched_labels.txt"), 'w') as f:
        f.write("매칭되지 않은 라벨 파일들:\n")
        f.write("="*40 + "\n")
        for lbl in sorted(unmatched_labels):
            f.write(f"{lbl}\n")
    
    print(f"\n매칭되지 않은 파일 목록이 저장되었습니다:")
    print(f"  - {output_dir}/unmatched_images.txt")
    print(f"  - {output_dir}/unmatched_labels.txt")

if __name__ == "__main__":
    print("이미지-라벨 매칭 파일 분류 도구")
    print("="*50)
    
    # 디렉토리 경로 입력
    images_dir = input("이미지 파일들이 있는 디렉토리 경로: ").strip()
    if not os.path.exists(images_dir):
        print("이미지 디렉토리가 존재하지 않습니다.")
        exit(1)
    
    labels_dir = input("라벨 파일들이 있는 디렉토리 경로: ").strip()
    if not os.path.exists(labels_dir):
        print("라벨 디렉토리가 존재하지 않습니다.")
        exit(1)
    
    output_dir = input("매칭된 파일들을 저장할 디렉토리 경로: ").strip()
    if not output_dir:
        # 이미지 디렉토리와 같은 레벨에 기본 디렉토리 생성
        parent_dir = os.path.dirname(images_dir)
        output_dir = os.path.join(parent_dir, "matched_files")
        print(f"기본 저장 위치를 사용합니다: {output_dir}")
    
    # 매칭 실행
    matched, unmatched_img, unmatched_lbl = match_images_labels(images_dir, labels_dir, output_dir)
    
    # 매칭되지 않은 파일 목록 저장 여부 확인
    save_list = input("\n매칭되지 않은 파일 목록을 텍스트 파일로 저장하시겠습니까? (y/n): ").strip().lower()
    if save_list == 'y':
        save_unmatched_list(images_dir, labels_dir, output_dir)
    
    print("\n작업 완료!")