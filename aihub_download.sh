#!/bin/bash

# AIHub Shell 백그라운드 다운로드 스크립트 (Training 원천데이터만)
# 사용법: nohup ./aihub_download.sh > download.log 2>&1 &

# 색상 정의
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# 설정 변수
API_KEY="279300E8-B16C-4286-B021-958455C3F567"
DATASET_KEY="495"
DOWNLOAD_DIR="/volume1/AI_HUB"
LOG_DIR="/volume1/AI_HUB/logs"

# 다운로드할 파일 키 목록 (Training 원천데이터만 4개)
declare -a TARGET_FILES=(
    "53362"  # TS_PET_0.zip (99.69 GB)
    "53364"  # TS_PE_0.zip (100.03 GB)
    "53367"  # TS_PP_0.zip (100.03 GB)
    "53369"  # TS_PS_0.zip (51.23 GB)
)

# 파일 정보 (크기와 이름)
declare -A FILE_INFO=(
    ["53362"]="TS_PET_0.zip|99.69GB"
    ["53364"]="TS_PE_0.zip|100.03GB"
    ["53367"]="TS_PP_0.zip|100.03GB"
    ["53369"]="TS_PS_0.zip|51.23GB"
)

# 로그 함수
log_info() {
    echo -e "${GREEN}[INFO]${NC} $(date '+%Y-%m-%d %H:%M:%S') $1" | tee -a "${LOG_DIR}/download.log"
}

log_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $(date '+%Y-%m-%d %H:%M:%S') $1" | tee -a "${LOG_DIR}/download.log"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $(date '+%Y-%m-%d %H:%M:%S') $1" | tee -a "${LOG_DIR}/download.log"
}

# 초기 설정 함수
setup_environment() {
    log_info "Setting up environment..."
    
    # 디렉토리 생성
    mkdir -p "$DOWNLOAD_DIR"
    mkdir -p "$LOG_DIR"
    
    # AIHub Shell 다운로드 및 설정 (이미 없다면)
    if [ ! -f "/usr/bin/aihubshell" ]; then
        log_info "Downloading aihubshell..."
        cd /tmp
        curl -o "aihubshell" https://api.aihub.or.kr/api/aihubshell.do
        chmod +x aihubshell
        sudo cp aihubshell /usr/bin/
        log_info "AIHub Shell installed successfully"
    else
        log_info "AIHub Shell already installed"
    fi
    
    # 다운로드 디렉토리로 이동
    cd "$DOWNLOAD_DIR"
    
    # 진행 상태 파일 초기화
    echo "0" > "${LOG_DIR}/progress.txt"
    echo "$(date '+%Y-%m-%d %H:%M:%S') - Download started" > "${LOG_DIR}/status.txt"
}

# 진행 상태 업데이트
update_progress() {
    local current=$1
    local total=$2
    local percentage=$((current * 100 / total))
    
    echo "$percentage" > "${LOG_DIR}/progress.txt"
    echo "$(date '+%Y-%m-%d %H:%M:%S') - Progress: $current/$total files ($percentage%)" >> "${LOG_DIR}/status.txt"
    log_info "Progress: $current/$total files completed ($percentage%)"
}

# 단일 파일 다운로드 함수
download_single_file() {
    local file_key=$1
    local info="${FILE_INFO[$file_key]}"
    local filename=$(echo "$info" | cut -d'|' -f1)
    local filesize=$(echo "$info" | cut -d'|' -f2)
    
    log_info "Starting download: $filename ($filesize) - Key: $file_key"
    
    # 이미 다운로드된 파일 확인
    if [ -f "$filename" ]; then
        log_warning "File already exists: $filename - Skipping"
        return 0
    fi
    
    # 부분 다운로드된 파일 확인 (AIHub Shell이 자동으로 이어받기 지원)
    if ls "${filename}".part* 1> /dev/null 2>&1; then
        log_info "Found partial download files for $filename, will resume..."
    fi
    
    # AIHub Shell을 사용하여 다운로드
    local max_retries=5  # 큰 파일이므로 재시도 횟수 증가
    local retry_count=0
    
    while [ $retry_count -lt $max_retries ]; do
        log_info "Download attempt $((retry_count + 1))/$max_retries for $filename"
        
        # AIHub Shell 명령어 실행
        if timeout 14400 aihubshell -mode d -datasetkey "$DATASET_KEY" -filekey "$file_key" -aihubapikey "$API_KEY"; then
            log_info "Successfully downloaded: $filename"
            
            # 다운로드 완료 후 파일 크기 확인
            if [ -f "$filename" ]; then
                local actual_size=$(stat -c%s "$filename" 2>/dev/null || echo "0")
                log_info "Downloaded file size: $actual_size bytes"
                return 0
            else
                log_warning "Download reported success but file not found: $filename"
            fi
        else
            retry_count=$((retry_count + 1))
            log_warning "Download failed for $filename (Attempt $retry_count/$max_retries)"
            
            if [ $retry_count -lt $max_retries ]; then
                local wait_time=$((retry_count * 60))  # 큰 파일이므로 대기시간 증가
                log_info "Waiting $wait_time seconds before retry..."
                sleep $wait_time
            fi
        fi
    done
    
    log_error "Failed to download $filename after $max_retries attempts"
    echo "$file_key|$filename|FAILED|$(date)" >> "${LOG_DIR}/failed_downloads.txt"
    return 1
}

# 메인 다운로드 함수
main_download() {
    log_info "Starting AIHub Training data download process"
    log_info "Dataset: 폐플라스틱 이미지 데이터 (Training 원천데이터)"
    log_info "Total files to download: ${#TARGET_FILES[@]}"
    
    # 파일 목록 출력
    log_info "Files to download:"
    for file_key in "${TARGET_FILES[@]}"; do
        local info="${FILE_INFO[$file_key]}"
        local filename=$(echo "$info" | cut -d'|' -f1)
        local filesize=$(echo "$info" | cut -d'|' -f2)
        log_info "  - $filename ($filesize) [Key: $file_key]"
    done
    
    local completed_count=0
    local failed_count=0
    local total_count=${#TARGET_FILES[@]}
    
    # 각 파일을 순차적으로 다운로드 (큰 파일들이므로 안정성 우선)
    for file_key in "${TARGET_FILES[@]}"; do
        log_info "===== Starting download for file key: $file_key ====="
        
        if download_single_file "$file_key"; then
            completed_count=$((completed_count + 1))
            log_info "Completed: $completed_count/$total_count files"
        else
            failed_count=$((failed_count + 1))
            log_error "Failed: File key $file_key"
        fi
        
        update_progress $completed_count $total_count
        
        # 파일 간 대기 시간 (시스템 안정성)
        if [ $completed_count -lt $total_count ]; then
            log_info "Waiting 120 seconds before next download..."
            sleep 120
        fi
    done
    
    # 최종 결과 출력
    log_info "===== Download process completed! ====="
    log_info "Successfully downloaded: $completed_count files"
    log_info "Failed downloads: $failed_count files"
    
    # 다운로드된 파일 목록 및 크기 확인
    log_info "Downloaded files summary:"
    for file_key in "${TARGET_FILES[@]}"; do
        local info="${FILE_INFO[$file_key]}"
        local filename=$(echo "$info" | cut -d'|' -f1)
        
        if [ -f "$filename" ]; then
            local file_size=$(ls -lh "$filename" | awk '{print $5}')
            log_info "  ✓ $filename ($file_size)"
        else
            log_error "  ✗ $filename (Missing)"
        fi
    done
    
    # 최종 상태 업데이트
    echo "$(date '+%Y-%m-%d %H:%M:%S') - Download completed: $completed_count/$total_count files" >> "${LOG_DIR}/status.txt"
    
    if [ $failed_count -eq 0 ]; then
        echo "SUCCESS" > "${LOG_DIR}/final_status.txt"
        log_info "All training data files downloaded successfully!"
    else
        echo "PARTIAL_SUCCESS" > "${LOG_DIR}/final_status.txt"
        log_warning "Download completed with $failed_count failures"
        log_info "Check ${LOG_DIR}/failed_downloads.txt for failed files"
    fi
    
    # 총 다운로드 크기 계산
    local total_size=$(du -sh "$DOWNLOAD_DIR" 2>/dev/null | cut -f1)
    log_info "Total downloaded size: $total_size"
}

# 디스크 공간 확인
check_disk_space() {
    local available_space=$(df -BG "$DOWNLOAD_DIR" | awk 'NR==2 {print $4}' | sed 's/G//')
    local required_space=400  # 약 350GB + 여유공간
    
    log_info "Checking disk space..."
    log_info "Available space: ${available_space}GB"
    log_info "Required space: ${required_space}GB"
    
    if [ "$available_space" -lt "$required_space" ]; then
        log_error "Insufficient disk space! Available: ${available_space}GB, Required: ${required_space}GB"
        exit 1
    else
        log_info "Disk space check passed"
    fi
}

# 종료 시그널 핸들링
cleanup() {
    log_info "Received termination signal, cleaning up..."
    echo "$(date '+%Y-%m-%d %H:%M:%S') - Download interrupted" >> "${LOG_DIR}/status.txt"
    echo "INTERRUPTED" > "${LOG_DIR}/final_status.txt"
    exit 0
}

# 설정 검증
validate_config() {
    log_info "Validating configuration..."
    log_info "API Key: ${API_KEY:0:8}...${API_KEY: -4}"
    log_info "Dataset Key: $DATASET_KEY"
    log_info "Download Directory: $DOWNLOAD_DIR"
    log_info "Log Directory: $LOG_DIR"
    log_info "Configuration validated"
}

# 진행 상황 모니터링 함수 (별도 실행용)
monitor_progress() {
    echo "=== AIHub Download Monitor ==="
    echo "Dataset: 폐플라스틱 이미지 데이터 (Training 원천데이터)"
    echo "Files: TS_PET_0.zip, TS_PE_0.zip, TS_PP_0.zip, TS_PS_0.zip"
    echo ""
    
    if [ -f "${LOG_DIR}/progress.txt" ]; then
        local progress=$(cat "${LOG_DIR}/progress.txt")
        echo "Progress: $progress%"
    fi
    
    if [ -f "${LOG_DIR}/status.txt" ]; then
        echo ""
        echo "Latest status:"
        tail -5 "${LOG_DIR}/status.txt"
    fi
    
    if [ -f "${LOG_DIR}/final_status.txt" ]; then
        local final_status=$(cat "${LOG_DIR}/final_status.txt")
        echo ""
        echo "Final status: $final_status"
    fi
    
    echo ""
    echo "Live log: tail -f ${LOG_DIR}/download.log"
}

# 메인 실행부
main() {
    # 트랩 설정
    trap cleanup SIGINT SIGTERM
    
    # 파라미터 확인
    if [ "$1" = "monitor" ]; then
        monitor_progress
        exit 0
    fi
    
    # 실행 시작
    log_info "===== AIHub Training Data Downloader ====="
    log_info "PID: $$"
    log_info "Target: 폐플라스틱 이미지 데이터 (Training 원천데이터 4개)"
    log_info "Estimated total size: ~350GB"
    log_info "Estimated time: 10-20 hours (depending on network speed)"
    
    # 설정 검증
    validate_config
    
    # 환경 설정
    setup_environment
    
    # 디스크 공간 확인
    check_disk_space
    
    # 다운로드 실행
    main_download
    
    log_info "Script execution completed"
}

# 스크립트 실행
main "$@"