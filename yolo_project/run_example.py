#!/usr/bin/env python3
"""
YOLOv11 학습 시스템 사용 예시

이 스크립트는 전체 워크플로우를 보여줍니다:
1. 데이터 검증 및 분할
2. 하이퍼파라미터 튜닝
3. 최종 모델 학습
"""

import subprocess
import sys
from pathlib import Path
import yaml

def run_command(command, description):
    """명령어 실행 및 결과 출력"""
    print(f"\n🚀 {description}")
    print(f"명령어: {command}")
    print("-" * 50)
    
    try:
        result = subprocess.run(command, shell=True, check=True, 
                               capture_output=True, text=True)
        print(result.stdout)
        if result.stderr:
            print("경고:", result.stderr)
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ 오류 발생: {e}")
        print(f"출력: {e.stdout}")
        print(f"에러: {e.stderr}")
        return False

def setup_example_dataset():
    """예시 데이터셋 구조 생성"""
    print("📁 예시 데이터셋 구조 생성...")
    
    # 기본 폴더 구조
    folders = [
        "data/images",
        "data/labels", 
        "config",
        "runs"
    ]
    
    for folder in folders:
        Path(folder).mkdir(parents=True, exist_ok=True)
    
    # 예시 dataset.yaml 생성
    dataset_config = {
        'path': str(Path('data').absolute()),
        'train': 'train/images',
        'val': 'val/images', 
        'test': 'test/images',
        'nc': 5,  # 예시: 5개 클래스
        'names': {
            0: 'plastic_bottle',
            1: 'plastic_container', 
            2: 'can',
            3: 'glass_bottle',
            4: 'paper_cup'
        }
    }
    
    with open('config/dataset.yaml', 'w') as f:
        yaml.dump(dataset_config, f, default_flow_style=False)
    
    print("✅ 예시 구조 생성 완료")

def main():
    print("🎯 YOLOv11 학습 시스템 데모")
    print("=" * 50)
    
    # 1. 예시 데이터셋 구조 생성
    setup_example_dataset()
    
    # 2. 라이브러리 설치 확인
    print("\n📦 필수 라이브러리 설치 확인...")
    if not run_command("pip install -q ultralytics optuna wandb", "라이브러리 설치"):
        print("⚠️ 라이브러리 설치에 실패했지만 계속 진행합니다.")
    
    # 실제 데이터가 있다면 다음 단계들을 실행
    data_path = Path("data/images")
    if not any(data_path.glob("*")):
        print("\n📝 사용법 안내:")
        print("1. data/images/ 폴더에 이미지 파일들을 넣으세요")
        print("2. data/labels/ 폴더에 YOLO 형식 라벨 파일들을 넣으세요")
        print("3. 아래 명령어들을 실행하세요:")
        print()
        
        # 예시 명령어들 출력
        commands = [
            {
                "desc": "데이터 검증",
                "cmd": "python data_utils.py --dataset-path data --action validate"
            },
            {
                "desc": "데이터 분할 (train/val/test)",
                "cmd": "python data_utils.py --dataset-path data --action split --train-ratio 0.7 --val-ratio 0.2 --test-ratio 0.1"
            },
            {
                "desc": "데이터셋 분석",
                "cmd": "python data_utils.py --dataset-path data --action analyze"
            },
            {
                "desc": "단일 모델 학습",
                "cmd": "python train.py --mode single --model yolov11n.pt --epochs 100 --batch-size 16"
            },
            {
                "desc": "그리드 서치 (빠른 테스트)",
                "cmd": "python train.py --mode grid_search"
            },
            {
                "desc": "베이지안 최적화 (50회 시도)",
                "cmd": "python train.py --mode hyperopt --trials 50"
            },
            {
                "desc": "W&B Sweep (20회 실행)",
                "cmd": "python train.py --mode wandb --wandb-count 20"
            }
        ]
        
        for i, cmd_info in enumerate(commands, 1):
            print(f"{i}. {cmd_info['desc']}")
            print(f"   {cmd_info['cmd']}")
            print()
        
        return
    
    # 실제 데이터가 있는 경우 워크플로우 실행
    print("\n📊 실제 데이터 발견! 워크플로우 시작...")
    
    # 3. 데이터 검증
    if not run_command("python data_utils.py --dataset-path data --action validate", 
                      "데이터셋 검증"):
        print("❌ 데이터 검증 실패")
        return
    
    # 4. 데이터 분할
    if not run_command("python data_utils.py --dataset-path data --action split", 
                      "데이터셋 분할"):
        print("❌ 데이터 분할 실패")
        return
    
    # 5. 데이터 분석
    run_command("python data_utils.py --dataset-path data --action analyze", 
               "데이터셋 분석")
    
    # 6. 빠른 테스트 학습
    print("\n🧪 빠른 테스트 학습 (10 에포크)...")
    if not run_command("python train.py --mode single --epochs 10 --batch-size 8", 
                      "빠른 테스트 학습"):
        print("⚠️ 테스트 학습 실패")
    
    # 7. 하이퍼파라미터 튜닝 옵션 제시
    print("\n🎯 하이퍼파라미터 튜닝 옵션:")
    print("1. 그리드 서치 (모든 조합 테스트)")
    print("2. 베이지안 최적화 (효율적)")
    print("3. W&B Sweep (클라우드 추적)")
    
    choice = input("\n선택하세요 (1-3, 또는 skip): ").strip()
    
    if choice == "1":
        run_command("python train.py --mode grid_search", 
                   "그리드 서치 하이퍼파라미터 튜닝")
    elif choice == "2":
        trials = input("시도 횟수 (기본 50): ").strip() or "50"
        run_command(f"python train.py --mode hyperopt --trials {trials}", 
                   "베이지안 최적화")
    elif choice == "3":
        count = input("실행 횟수 (기본 20): ").strip() or "20"
        run_command(f"python train.py --mode wandb --wandb-count {count}", 
                   "W&B Sweep")
    else:
        print("하이퍼파라미터 튜닝을 건너뜁니다.")
    
    # 8. 최종 학습
    final_choice = input("\n최종 모델 학습을 진행하시겠습니까? (y/n): ").strip().lower()
    if final_choice == 'y':
        epochs = input("에포크 수 (기본 100): ").strip() or "100"
        model = input("모델 크기 (n/s/m/l/x, 기본 s): ").strip() or "s"
        
        run_command(f"python train.py --mode single --model yolov11{model}.pt --epochs {epochs}", 
                   "최종 모델 학습")
    
    print("\n🎉 워크플로우 완료!")
    print("📂 결과 확인:")
    print("   - runs/ 폴더에서 학습 결과 확인")
    print("   - data/dataset_analysis.png에서 데이터 분석 결과 확인")
    print("   - best 모델은 각 runs/train/exp*/weights/best.pt에 저장됨")

def show_advanced_usage():
    """고급 사용법 안내"""
    print("\n🔧 고급 사용법:")
    print("=" * 50)
    
    print("\n1. 커스텀 데이터 증강:")
    print("python train.py --mode single \\")
    print("  --epochs 100 \\")
    print("  --batch-size 16 \\")
    print("  --hsv-h 0.015 \\")
    print("  --hsv-s 0.7 \\")
    print("  --degrees 10.0 \\")
    print("  --translate 0.1 \\")
    print("  --scale 0.5 \\")
    print("  --fliplr 0.5")
    
    print("\n2. 다중 GPU 학습:")
    print("python train.py --mode single --device 0,1,2,3")
    
    print("\n3. 재시작 학습:")
    print("python train.py --mode single --resume runs/train/exp/weights/last.pt")
    
    print("\n4. 사전 훈련 모델 사용:")
    print("python train.py --mode single --model path/to/custom_model.pt")
    
    print("\n5. 배치 추론:")
    print("from ultralytics import YOLO")
    print("model = YOLO('runs/train/exp/weights/best.pt')")
    print("results = model.predict('path/to/images/', save=True)")
    
    print("\n6. 모델 내보내기:")
    print("model.export(format='onnx')  # ONNX")
    print("model.export(format='engine')  # TensorRT")
    print("model.export(format='coreml')  # CoreML")

def check_system_requirements():
    """시스템 요구사항 확인"""
    print("\n💻 시스템 요구사항 확인:")
    print("=" * 50)
    
    # Python 버전
    python_version = sys.version
    print(f"Python: {python_version}")
    
    # GPU 확인
    try:
        import torch
        print(f"PyTorch: {torch.__version__}")
        print(f"CUDA 사용 가능: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"GPU 개수: {torch.cuda.device_count()}")
            for i in range(torch.cuda.device_count()):
                print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
        else:
            print("⚠️ GPU를 사용할 수 없습니다. CPU 모드로 동작합니다.")
    except ImportError:
        print("❌ PyTorch가 설치되지 않았습니다.")
    
    # 메모리 확인
    try:
        import psutil
        mem = psutil.virtual_memory()
        print(f"RAM: {mem.total // (1024**3)}GB (사용 가능: {mem.available // (1024**3)}GB)")
        
        disk = psutil.disk_usage('/')
        print(f"디스크: {disk.total // (1024**3)}GB (사용 가능: {disk.free // (1024**3)}GB)")
    except ImportError:
        print("psutil이 설치되지 않아 메모리 정보를 확인할 수 없습니다.")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="YOLOv11 학습 시스템 데모")
    parser.add_argument("--advanced", action="store_true", help="고급 사용법 표시")
    parser.add_argument("--check-system", action="store_true", help="시스템 요구사항 확인")
    
    args = parser.parse_args()
    
    if args.check_system:
        check_system_requirements()
    elif args.advanced:
        show_advanced_usage()
    else:
        main()