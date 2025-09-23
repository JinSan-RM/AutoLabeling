import os
import glob
from pathlib import Path

def convert_existing_labels(label_dir, output_dir=None):
    """
    기존 YOLO 레이블 파일들의 클래스 인덱스를 새로운 27클래스 체계로 변경
    
    Args:
        label_dir (str): 기존 레이블 파일들이 있는 디렉토리
        output_dir (str): 변경된 레이블을 저장할 디렉토리 (None이면 원본 덮어쓰기)
    """
    
    # 기존 클래스 → 새 클래스 매핑
    class_mapping = {
        # 기존 9번(페트), 10번(플라스틱) → 삭제 (매핑 안함)
        # 기존 11번 이후는 -2씩 앞당기기 (9,10번이 삭제되어서)
        11: 9,   # 11 → 9
        12: 10,  # 12 → 10  
        13: 11,  # 13 → 11
        14: 12,  # 14 → 12
        15: 13,  # 15 → 13
        # 기존 16,17,18번 플라스틱 관련 → 삭제 (매핑 안함)
        19: 14,  # 19 → 14
        20: 15,  # 20 → 15
        21: 16,  # 21 → 16
        22: 17,  # 22 → 17
        23: 18,  # 23 → 18
        # 기존 24번 플라스틱 관련 → 삭제 (매핑 안함)
        25: 19,  # 25 → 19
        26: 20,  # 26 → 20
        27: 21,  # 27 → 21
        28: 22,  # 28 → 22
        29: 23,  # 29 → 23
        30: 24,  # 30 → 24
        31: 25,  # 31 → 25
        32: 26,  # 32 → 26
        33: 27   # 33 → 27
    }
    
    # 삭제할 클래스들 (매핑에서 제외)
    deleted_classes = {9, 10, 16, 17, 18, 24}
    
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # 처리 통계
    total_files = 0
    converted_files = 0
    deleted_annotations = 0
    converted_annotations = 0
    
    # 레이블 파일들 찾기
    label_files = glob.glob(os.path.join(label_dir, "*.txt"))
    
    print(f"처리할 레이블 파일 수: {len(label_files)}")
    print("클래스 변경 매핑:")
    print("기존 → 새로운")
    for old_cls, new_cls in class_mapping.items():
        print(f"  {old_cls} → {new_cls}")
    print(f"삭제될 클래스: {deleted_classes}")
    print("-" * 50)
    
    for label_file in label_files:
        total_files += 1
        filename = os.path.basename(label_file)
        
        # 레이블 파일 읽기
        with open(label_file, 'r') as f:
            lines = f.readlines()
        
        new_lines = []
        file_changed = False
        file_deleted_count = 0
        file_converted_count = 0
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
                
            parts = line.split()
            if len(parts) < 5:
                continue
                
            old_class = int(parts[0])
            
            # 삭제할 클래스인지 확인
            if old_class in deleted_classes:
                file_deleted_count += 1
                deleted_annotations += 1
                print(f"  삭제: {filename} - 클래스 {old_class}")
                continue
            
            # 클래스 매핑 적용
            if old_class in class_mapping:
                new_class = class_mapping[old_class]
                parts[0] = str(new_class)
                new_line = ' '.join(parts)
                new_lines.append(new_line)
                file_converted_count += 1
                converted_annotations += 1
                file_changed = True
                print(f"  변경: {filename} - 클래스 {old_class} → {new_class}")
            elif old_class <= 8:  # 0~8번 클래스는 그대로 유지
                new_lines.append(line)
            else:
                print(f"  경고: {filename} - 알 수 없는 클래스 {old_class}")
                new_lines.append(line)  # 그대로 유지
        
        # 변경된 내용이 있거나 삭제된 어노테이션이 있으면 파일 저장
        if file_changed or file_deleted_count > 0:
            output_file = os.path.join(output_dir or label_dir, filename)
            
            if new_lines:  # 남은 어노테이션이 있으면 저장
                with open(output_file, 'w') as f:
                    f.write('\n'.join(new_lines) + '\n')
                converted_files += 1
            else:  # 모든 어노테이션이 삭제되었으면 빈 파일 또는 파일 삭제
                print(f"  주의: {filename} - 모든 어노테이션이 삭제됨")
                with open(output_file, 'w') as f:
                    pass  # 빈 파일 생성
                converted_files += 1
    
    # 결과 출력
    print("\n" + "="*50)
    print("변환 완료!")
    print(f"전체 처리 파일: {total_files}")
    print(f"변경된 파일: {converted_files}")
    print(f"삭제된 어노테이션: {deleted_annotations}")
    print(f"변경된 어노테이션: {converted_annotations}")
    
    if output_dir:
        print(f"결과 저장 위치: {output_dir}")
    else:
        print("원본 파일이 덮어쓰였습니다.")

def create_class_names_file(output_path="classes.txt"):
    """새로운 27클래스 이름 파일 생성"""
    
    class_names = [
        "알루미늄 캔",           # 0
        "배터리",               # 1  
        "갈색 유리",            # 2
        "골판지",               # 3
        "옷",                   # 4
        "녹색 유리",            # 5
        "금속",                 # 6
        "종이",                 # 7
        "플라스틱 백",          # 8
        "PET",                  # 9 (새로 추가)
        "PS",                   # 10 (새로 추가)  
        "PP",                   # 11 (새로 추가)
        "PE",                   # 12 (새로 추가)
        "신발",                 # 13 (기존 15)
        "쓰레기",               # 14 (기존 19)
        "흰색 유리",            # 15 (기존 20)
        "나무",                 # 16 (기존 21)
        "노란색 유리",          # 17 (기존 22)
        "화장품 용기",          # 18 (기존 23)
        "음식 쓰레기",          # 19 (기존 25)
        "유리",                 # 20 (기존 26)
        "전구",                 # 21 (기존 27)
        "거울",                 # 22 (기존 28)
        "네온 등",              # 23 (기존 29)
        "베개",                 # 24 (기존 30)
        "플라스틱 용기 뚜껑",   # 25 (기존 31)
        "플라스틱 용기",        # 26 (기존 32)
        "플라스틱 용기 & 병"    # 27 (기존 33)
    ]
    
    with open(output_path, 'w', encoding='utf-8') as f:
        for i, name in enumerate(class_names):
            f.write(f"{i}: {name}\n")
    
    print(f"클래스 이름 파일이 {output_path}에 생성되었습니다.")

if __name__ == "__main__":
    # 현재 디렉토리를 기본값으로 사용
    current_dir = os.getcwd()
    label_directory = input(f"레이블 파일이 있는 디렉토리 경로를 입력하세요 (기본값: {current_dir}): ").strip()
    
    # 입력이 비어있으면 현재 디렉토리 사용
    if not label_directory:
        label_directory = current_dir
    
    if not os.path.exists(label_directory):
        print("디렉토리가 존재하지 않습니다.")
        exit(1)
    
    print(f"처리할 디렉토리: {label_directory}")
    
    # 입력 디렉토리와 같은 레벨에 converted_labels 폴더 생성
    parent_dir = os.path.dirname(label_directory)
    output_directory = os.path.join(parent_dir, "converted_labels")
    print(f"변환된 파일을 {output_directory}에 저장합니다.")
    
    # 레이블 변환 실행
    convert_existing_labels(label_directory, output_directory)
    
    # 클래스 이름 파일 생성
    create_choice = input("\n새로운 클래스 이름 파일을 생성하시겠습니까? (y/n): ").strip().lower()
    if create_choice == 'y':
        create_class_names_file()