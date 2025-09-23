#!/usr/bin/env python3
"""
YOLOv11 모델 학습 및 하이퍼파라미터 튜닝 스크립트

사용법:
    python train.py --mode single --model yolov11n.pt
    python train.py --mode grid_search
    python train.py --mode hyperopt --trials 50
"""

import argparse
import os
import yaml
from pathlib import Path
import itertools
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# 필수 라이브러리 import
try:
    from ultralytics import YOLO
    import optuna
    import wandb
except ImportError as e:
    print(f"필수 라이브러리가 설치되지 않았습니다: {e}")
    print("다음 명령어로 설치하세요: pip install -r requirements.txt")
    exit(1)

class YOLOv11Trainer:
    def __init__(self, data_config='config/dataset.yaml'):
        self.data_config = data_config
        self.results_dir = Path('runs/train')
        self.results_dir.mkdir(parents=True, exist_ok=True)
        
        # 최고 성능 추적
        self.best_results = {
            'best_map50': 0.0,
            'best_map50_95': 0.0,
            'best_params': {},
            'best_model_path': None
        }
        
    def single_train(self, model_size='n', epochs=100, imgsz=640, batch_size=16, 
                     lr0=0.01, weight_decay=0.0005, patience=50, **kwargs):
        """단일 모델 학습"""
        print(f"\n🚀 YOLOv11{model_size} 모델 학습 시작")
        print(f"📋 설정: epochs={epochs}, imgsz={imgsz}, batch={batch_size}")
        
        # 모델 로드
        model = YOLO(f'yolov11{model_size}.pt')
        
        # 학습 실행
        results = model.train(
            data=self.data_config,
            epochs=epochs,
            imgsz=imgsz,
            batch=batch_size,
            lr0=lr0,
            weight_decay=weight_decay,
            patience=patience,
            device='auto',  # GPU 자동 감지
            workers=8,
            project='runs/train',
            name=f'yolov11{model_size}_{datetime.now().strftime("%Y%m%d_%H%M%S")}',
            exist_ok=True,
            pretrained=True,
            optimizer='AdamW',
            verbose=True,
            seed=42,
            deterministic=True,
            single_cls=False,
            rect=False,
            cos_lr=True,
            close_mosaic=10,
            resume=False,
            amp=True,  # Automatic Mixed Precision
            fraction=1.0,
            profile=False,
            # 추가 하이퍼파라미터
            **kwargs
        )
        
        # 결과 출력
        if hasattr(results, 'results_dict'):
            metrics = results.results_dict
            print(f"\n📊 학습 완료 결과:")
            print(f"   mAP@0.5: {metrics.get('metrics/mAP50(B)', 0):.4f}")
            print(f"   mAP@0.5:0.95: {metrics.get('metrics/mAP50-95(B)', 0):.4f}")
            print(f"   Precision: {metrics.get('metrics/precision(B)', 0):.4f}")
            print(f"   Recall: {metrics.get('metrics/recall(B)', 0):.4f}")
        
        return results

    def grid_search(self):
        """그리드 서치를 통한 하이퍼파라미터 튜닝"""
        print("\n🔍 그리드 서치를 통한 하이퍼파라미터 튜닝 시작")
        
        # 하이퍼파라미터 그리드 정의
        param_grid = {
            'model_size': ['n', 's'],  # nano, small
            'lr0': [0.001, 0.01, 0.1],
            'weight_decay': [0.0001, 0.0005, 0.001],
            'batch_size': [8, 16, 32],
            'imgsz': [640, 800],
            'optimizer': ['AdamW', 'SGD'],
            'cos_lr': [True, False]
        }
        
        # 모든 조합 생성
        param_combinations = list(itertools.product(*param_grid.values()))
        total_combinations = len(param_combinations)
        
        print(f"📊 총 {total_combinations}개의 조합을 테스트합니다")
        
        results_log = []
        
        for i, params in enumerate(param_combinations):
            param_dict = dict(zip(param_grid.keys(), params))
            
            print(f"\n진행상황: {i+1}/{total_combinations}")
            print(f"🧪 테스트 파라미터: {param_dict}")
            
            try:
                # 모델 학습
                model = YOLO(f'yolov11{param_dict["model_size"]}.pt')
                
                run_name = f'grid_search_{i+1:03d}_{datetime.now().strftime("%H%M%S")}'
                
                results = model.train(
                    data=self.data_config,
                    epochs=50,  # 그리드 서치는 짧게
                    imgsz=param_dict['imgsz'],
                    batch=param_dict['batch_size'],
                    lr0=param_dict['lr0'],
                    weight_decay=param_dict['weight_decay'],
                    optimizer=param_dict['optimizer'],
                    cos_lr=param_dict['cos_lr'],
                    patience=20,
                    device='auto',
                    project='runs/grid_search',
                    name=run_name,
                    exist_ok=True,
                    verbose=False
                )
                
                # 결과 저장
                if hasattr(results, 'results_dict'):
                    metrics = results.results_dict
                    map50 = metrics.get('metrics/mAP50(B)', 0)
                    map50_95 = metrics.get('metrics/mAP50-95(B)', 0)
                    
                    result_entry = {
                        'run_id': i + 1,
                        'params': param_dict,
                        'map50': map50,
                        'map50_95': map50_95,
                        'model_path': f'runs/grid_search/{run_name}/weights/best.pt'
                    }
                    
                    results_log.append(result_entry)
                    
                    # 최고 성능 업데이트
                    if map50_95 > self.best_results['best_map50_95']:
                        self.best_results.update({
                            'best_map50': map50,
                            'best_map50_95': map50_95,
                            'best_params': param_dict,
                            'best_model_path': result_entry['model_path']
                        })
                    
                    print(f"✅ mAP@0.5: {map50:.4f}, mAP@0.5:0.95: {map50_95:.4f}")
                
            except Exception as e:
                print(f"❌ 학습 실패: {e}")
                continue
        
        # 결과 저장
        self._save_results(results_log, 'grid_search_results.json')
        self._print_best_results()
        
        return results_log

    def hyperopt_tuning(self, n_trials=100):
        """Optuna를 사용한 베이지안 최적화"""
        print(f"\n🎯 Optuna 베이지안 최적화 ({n_trials}회 시도)")
        
        def objective(trial):
            # 하이퍼파라미터 샘플링
            params = {
                'model_size': trial.suggest_categorical('model_size', ['n', 's', 'm']),
                'lr0': trial.suggest_float('lr0', 1e-4, 1e-1, log=True),
                'weight_decay': trial.suggest_float('weight_decay', 1e-5, 1e-2, log=True),
                'batch_size': trial.suggest_categorical('batch_size', [8, 16, 32, 64]),
                'imgsz': trial.suggest_categorical('imgsz', [640, 800, 1024]),
                'hsv_h': trial.suggest_float('hsv_h', 0.0, 0.1),
                'hsv_s': trial.suggest_float('hsv_s', 0.0, 0.9),
                'hsv_v': trial.suggest_float('hsv_v', 0.0, 0.9),
                'degrees': trial.suggest_float('degrees', 0.0, 45.0),
                'translate': trial.suggest_float('translate', 0.0, 0.9),
                'scale': trial.suggest_float('scale', 0.0, 0.9),
                'shear': trial.suggest_float('shear', 0.0, 10.0),
                'perspective': trial.suggest_float('perspective', 0.0, 0.001),
                'flipud': trial.suggest_float('flipud', 0.0, 1.0),
                'fliplr': trial.suggest_float('fliplr', 0.0, 1.0),
                'mosaic': trial.suggest_float('mosaic', 0.0, 1.0),
                'mixup': trial.suggest_float('mixup', 0.0, 1.0),
                'copy_paste': trial.suggest_float('copy_paste', 0.0, 1.0)
            }
            
            try:
                model = YOLO(f'yolov11{params["model_size"]}.pt')
                
                run_name = f'optuna_trial_{trial.number:03d}'
                
                results = model.train(
                    data=self.data_config,
                    epochs=30,  # 베이지안 최적화는 더 짧게
                    imgsz=params['imgsz'],
                    batch=params['batch_size'],
                    lr0=params['lr0'],
                    weight_decay=params['weight_decay'],
                    hsv_h=params['hsv_h'],
                    hsv_s=params['hsv_s'],
                    hsv_v=params['hsv_v'],
                    degrees=params['degrees'],
                    translate=params['translate'],
                    scale=params['scale'],
                    shear=params['shear'],
                    perspective=params['perspective'],
                    flipud=params['flipud'],
                    fliplr=params['fliplr'],
                    mosaic=params['mosaic'],
                    mixup=params['mixup'],
                    copy_paste=params['copy_paste'],
                    patience=15,
                    device='auto',
                    project='runs/hyperopt',
                    name=run_name,
                    exist_ok=True,
                    verbose=False
                )
                
                if hasattr(results, 'results_dict'):
                    metrics = results.results_dict
                    map50_95 = metrics.get('metrics/mAP50-95(B)', 0)
                    
                    # 최고 성능 추적
                    if map50_95 > self.best_results['best_map50_95']:
                        self.best_results.update({
                            'best_map50': metrics.get('metrics/mAP50(B)', 0),
                            'best_map50_95': map50_95,
                            'best_params': params,
                            'best_model_path': f'runs/hyperopt/{run_name}/weights/best.pt'
                        })
                    
                    return map50_95
                else:
                    return 0.0
                    
            except Exception as e:
                print(f"Trial {trial.number} 실패: {e}")
                return 0.0
        
        # Optuna 스터디 생성
        study = optuna.create_study(
            direction='maximize',
            sampler=optuna.samplers.TPESampler(seed=42),
            pruner=optuna.pruners.MedianPruner()
        )
        
        # 최적화 실행
        study.optimize(objective, n_trials=n_trials, timeout=None)
        
        # 결과 출력
        print("\n🏆 Optuna 최적화 완료!")
        print(f"최고 mAP@0.5:0.95: {study.best_value:.4f}")
        print(f"최적 파라미터: {study.best_params}")
        
        # 결과 저장
        optuna_results = {
            'best_value': study.best_value,
            'best_params': study.best_params,
            'trials': len(study.trials),
            'study_stats': {
                'number_of_trials': len(study.trials),
                'best_trial': study.best_trial.number,
                'duration': str(study.trials[-1].datetime_complete - study.trials[0].datetime_start)
            }
        }
        
        self._save_results([optuna_results], 'optuna_results.json')
        self._print_best_results()
        
        return study

    def wandb_sweep(self, sweep_config=None, count=20):
        """Weights & Biases Sweep을 사용한 하이퍼파라미터 튜닝"""
        try:
            import wandb
        except ImportError:
            print("❌ wandb가 설치되지 않았습니다. pip install wandb로 설치하세요.")
            return
        
        if sweep_config is None:
            sweep_config = {
                'method': 'bayes',
                'metric': {'goal': 'maximize', 'name': 'mAP50-95'},
                'parameters': {
                    'lr0': {'distribution': 'log_uniform', 'min': -4, 'max': -1},
                    'weight_decay': {'distribution': 'log_uniform', 'min': -5, 'max': -2},
                    'batch_size': {'values': [8, 16, 32]},
                    'imgsz': {'values': [640, 800]},
                    'hsv_h': {'distribution': 'uniform', 'min': 0.0, 'max': 0.1},
                    'hsv_s': {'distribution': 'uniform', 'min': 0.0, 'max': 0.9},
                    'hsv_v': {'distribution': 'uniform', 'min': 0.0, 'max': 0.9},
                }
            }
        
        def train_with_wandb():
            run = wandb.init()
            config = wandb.config
            
            model = YOLO('yolov11n.pt')
            
            results = model.train(
                data=self.data_config,
                epochs=30,
                imgsz=config.imgsz,
                batch=config.batch_size,
                lr0=config.lr0,
                weight_decay=config.weight_decay,
                hsv_h=config.hsv_h,
                hsv_s=config.hsv_s,
                hsv_v=config.hsv_v,
                patience=15,
                device='auto',
                project='runs/wandb_sweep',
                name=f'sweep_{run.name}',
                exist_ok=True
            )
            
            if hasattr(results, 'results_dict'):
                metrics = results.results_dict
                wandb.log({
                    'mAP50': metrics.get('metrics/mAP50(B)', 0),
                    'mAP50-95': metrics.get('metrics/mAP50-95(B)', 0),
                    'precision': metrics.get('metrics/precision(B)', 0),
                    'recall': metrics.get('metrics/recall(B)', 0)
                })
        
        # Sweep 생성 및 실행
        sweep_id = wandb.sweep(sweep_config, project="yolov11-tuning")
        wandb.agent(sweep_id, train_with_wandb, count=count)
        
        print(f"🌐 W&B Sweep 완료! 결과 확인: https://wandb.ai/")

    def _save_results(self, results, filename):
        """결과를 JSON 파일로 저장"""
        results_file = self.results_dir / filename
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False, default=str)
        print(f"💾 결과가 저장되었습니다: {results_file}")

    def _print_best_results(self):
        """최고 성능 결과 출력"""
        print(f"\n🏆 === 최고 성능 결과 ===")
        print(f"📊 Best mAP@0.5: {self.best_results['best_map50']:.4f}")
        print(f"📊 Best mAP@0.5:0.95: {self.best_results['best_map50_95']:.4f}")
        print(f"⚙️  Best Parameters: {self.best_results['best_params']}")
        print(f"💾 Best Model: {self.best_results['best_model_path']}")

def main():
    parser = argparse.ArgumentParser(description='YOLOv11 하이퍼파라미터 튜닝')
    parser.add_argument('--mode', type=str, default='single',
                       choices=['single', 'grid_search', 'hyperopt', 'wandb'],
                       help='학습 모드 선택')
    parser.add_argument('--model', type=str, default='yolov11n.pt',
                       help='사용할 모델 (yolov11n.pt, yolov11s.pt, etc.)')
    parser.add_argument('--epochs', type=int, default=100,
                       help='학습 에포크 수')
    parser.add_argument('--batch-size', type=int, default=16,
                       help='배치 크기')
    parser.add_argument('--imgsz', type=int, default=640,
                       help='이미지 크기')
    parser.add_argument('--lr0', type=float, default=0.01,
                       help='초기 학습률')
    parser.add_argument('--weight-decay', type=float, default=0.0005,
                       help='가중치 감쇠')
    parser.add_argument('--patience', type=int, default=50,
                       help='조기 종료 대기 에포크')
    parser.add_argument('--data', type=str, default='config/dataset.yaml',
                       help='데이터셋 설정 파일')
    parser.add_argument('--trials', type=int, default=100,
                       help='Optuna 시도 횟수')
    parser.add_argument('--wandb-count', type=int, default=20,
                       help='W&B Sweep 실행 횟수')
    
    args = parser.parse_args()
    
    # 트레이너 초기화
    trainer = YOLOv11Trainer(args.data)
    
    print("🚀 YOLOv11 하이퍼파라미터 튜닝 시작!")
    print(f"📝 모드: {args.mode}")
    print(f"📂 데이터셋: {args.data}")
    
    if args.mode == 'single':
        # 단일 모델 학습
        model_size = args.model.replace('yolov11', '').replace('.pt', '')
        trainer.single_train(
            model_size=model_size,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch_size=args.batch_size,
            lr0=args.lr0,
            weight_decay=args.weight_decay,
            patience=args.patience
        )
        
    elif args.mode == 'grid_search':
        # 그리드 서치
        trainer.grid_search()
        
    elif args.mode == 'hyperopt':
        # Optuna 베이지안 최적화
        trainer.hyperopt_tuning(args.trials)
        
    elif args.mode == 'wandb':
        # W&B Sweep
        trainer.wandb_sweep(count=args.wandb_count)
    
    print("\n✅ 모든 작업이 완료되었습니다!")

if __name__ == '__main__':
    main()