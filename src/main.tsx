import React, { useState, useRef, useEffect, useCallback } from 'react';
import { Camera, Upload, Download, Save, Trash2, RotateCcw, Play, Pause, ChevronLeft, ChevronRight, Square, Move, Settings, X, Monitor } from 'lucide-react';

const AutoLabelingApp = () => {
  // 상태 관리
  const [currentTab, setCurrentTab] = useState('camera'); // 'camera' or 'labeling'
  const [isStreaming, setIsStreaming] = useState(false);
  const [currentImage, setCurrentImage] = useState(null);
  const [images, setImages] = useState([]);
  const [currentImageIndex, setCurrentImageIndex] = useState(0);
  const [labels, setLabels] = useState([]);
  const [imageLabels, setImageLabels] = useState({}); // 각 이미지별 라벨 저장
  const [isDrawing, setIsDrawing] = useState(false);
  const [drawMode, setDrawMode] = useState('box'); // 'box' or 'move'
  const [selectedClass, setSelectedClass] = useState(0); // 현재 선택된 클래스
  const [startPoint, setStartPoint] = useState(null);
  const [currentBox, setCurrentBox] = useState(null);
  const [selectedLabel, setSelectedLabel] = useState(null);
  const [showSettings, setShowSettings] = useState(false);

  // 카메라 설정 상태
  const [cameraSettings, setCameraSettings] = useState({
    deviceId: '',
    resolution: '640x480',
    frameRate: 30,
    facingMode: 'environment' // 'user' for front, 'environment' for back
  });
  const [availableDevices, setAvailableDevices] = useState([]);

  // Refs
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const imageRef = useRef(null);
  const streamRef = useRef(null);

  // YOLO 클래스 (예시 - 실제로는 모델에 따라 수정)
  const yoloClasses = [
    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
    'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat',
    'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack'
  ];

  // 사용 가능한 카메라 디바이스 조회
  const getAvailableDevices = async () => {
    try {
      const devices = await navigator.mediaDevices.enumerateDevices();
      const videoDevices = devices.filter(device => device.kind === 'videoinput');
      setAvailableDevices(videoDevices);
      
      // 기본 디바이스 설정
      if (videoDevices.length > 0 && !cameraSettings.deviceId) {
        setCameraSettings(prev => ({
          ...prev,
          deviceId: videoDevices[0].deviceId
        }));
      }
    } catch (err) {
      console.error('디바이스 조회 오류:', err);
    }
  };

  // 컴포넌트 마운트 시 디바이스 조회
  useEffect(() => {
    getAvailableDevices();
  }, []);

  // 카메라 스트리밍 시작
  const startCamera = async () => {
    try {
      const [width, height] = cameraSettings.resolution.split('x').map(Number);
      
      const constraints = {
        video: {
          width: { ideal: width },
          height: { ideal: height },
          frameRate: { ideal: cameraSettings.frameRate }
        }
      };

      // 특정 디바이스 선택
      if (cameraSettings.deviceId) {
        constraints.video.deviceId = { exact: cameraSettings.deviceId };
      } else {
        constraints.video.facingMode = cameraSettings.facingMode;
      }

      const stream = await navigator.mediaDevices.getUserMedia(constraints);
      videoRef.current.srcObject = stream;
      streamRef.current = stream;
      setIsStreaming(true);
    } catch (err) {
      console.error('카메라 접근 오류:', err);
      alert('카메라에 접근할 수 없습니다: ' + err.message);
    }
  };

  // 카메라 스트리밍 중지
  const stopCamera = () => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach(track => track.stop());
      streamRef.current = null;
    }
    setIsStreaming(false);
  };

  // 카메라 설정 변경 시 재시작
  const applyCameraSettings = async () => {
    if (isStreaming) {
      stopCamera();
      setTimeout(() => {
        startCamera();
      }, 100);
    }
    setShowSettings(false);
  };

  // 이미지 캡쳐
  const captureImage = () => {
    if (!videoRef.current) return;
    
    const canvas = document.createElement('canvas');
    const ctx = canvas.getContext('2d');
    canvas.width = videoRef.current.videoWidth;
    canvas.height = videoRef.current.videoHeight;
    
    ctx.drawImage(videoRef.current, 0, 0);
    
    const imageData = canvas.toDataURL('image/jpeg');
    const newImage = {
      id: Date.now(),
      name: `capture_${Date.now()}.jpg`,
      data: imageData,
      width: canvas.width,
      height: canvas.height
    };
    
    setImages(prev => [...prev, newImage]);
    setCurrentImage(newImage);
    setCurrentImageIndex(images.length);
    
    // 새로 캡쳐한 이미지는 자동으로 AI 추론 실행
    setTimeout(() => {
      runAIInference();
    }, 100);
    
    // 캡쳐 후 라벨링 탭으로 이동
    setCurrentTab('labeling');
  };

  // 파일 업로드
  const handleFileUpload = (event) => {
    const files = Array.from(event.target.files);
    
    files.forEach(file => {
      const reader = new FileReader();
      reader.onload = (e) => {
        const img = new Image();
        img.onload = () => {
          const newImage = {
            id: Date.now() + Math.random(),
            name: file.name,
            data: e.target.result,
            width: img.width,
            height: img.height
          };
          
          setImages(prev => [...prev, newImage]);
          if (!currentImage) {
            setCurrentImage(newImage);
            setCurrentImageIndex(0);
            setCurrentTab('labeling');
            
            // 새로 업로드한 이미지는 자동으로 AI 추론 실행
            setTimeout(() => {
              runAIInference();
            }, 100);
          }
        };
        img.src = e.target.result;
      };
      reader.readAsDataURL(file);
    });
  };

  // AI 추론 시뮬레이션 (실제로는 API 호출)
  const runAIInference = async () => {
    if (!currentImage) return;
    
    // 시뮬레이션된 YOLO 결과 (랜덤하게 생성)
    const numDetections = Math.floor(Math.random() * 4) + 1; // 1-4개 랜덤 검출
    const mockDetections = [];
    
    for (let i = 0; i < numDetections; i++) {
      mockDetections.push({
        class: Math.floor(Math.random() * Math.min(yoloClasses.length, 10)),
        x: 0.2 + Math.random() * 0.6, // 0.2-0.8 사이
        y: 0.2 + Math.random() * 0.6,
        width: 0.1 + Math.random() * 0.3, // 0.1-0.4 사이
        height: 0.1 + Math.random() * 0.3,
        confidence: 0.5 + Math.random() * 0.5 // 0.5-1.0 사이
      });
    }
    
    const newLabels = mockDetections.map((det, index) => ({
      id: Date.now() + index,
      class: det.class,
      className: yoloClasses[det.class],
      x: det.x,
      y: det.y,
      width: det.width,
      height: det.height,
      confidence: det.confidence
    }));
    
    setLabels(newLabels);
  };

  // 마우스 이벤트 핸들러
  const getMousePosition = (e) => {
    const rect = canvasRef.current.getBoundingClientRect();
    const scaleX = currentImage.width / rect.width;
    const scaleY = currentImage.height / rect.height;
    
    return {
      x: (e.clientX - rect.left) * scaleX / currentImage.width,
      y: (e.clientY - rect.top) * scaleY / currentImage.height
    };
  };

  const handleMouseDown = (e) => {
    if (!currentImage) return;
    
    const pos = getMousePosition(e);
    
    if (drawMode === 'move') {
      // 클릭한 위치의 라벨 찾기
      const clickedLabel = labels.find(label => {
        const left = label.x - label.width / 2;
        const right = label.x + label.width / 2;
        const top = label.y - label.height / 2;
        const bottom = label.y + label.height / 2;
        
        return pos.x >= left && pos.x <= right && pos.y >= top && pos.y <= bottom;
      });
      
      setSelectedLabel(clickedLabel);
    } else {
      setIsDrawing(true);
      setStartPoint(pos);
      setCurrentBox({ x: pos.x, y: pos.y, width: 0, height: 0 });
    }
  };

  const handleMouseMove = (e) => {
    if (!isDrawing || !startPoint || !currentImage) return;
    
    const pos = getMousePosition(e);
    const width = Math.abs(pos.x - startPoint.x);
    const height = Math.abs(pos.y - startPoint.y);
    const x = Math.min(startPoint.x, pos.x) + width / 2;
    const y = Math.min(startPoint.y, pos.y) + height / 2;
    
    setCurrentBox({ x, y, width, height });
  };

  const handleMouseUp = () => {
    if (!isDrawing || !currentBox || currentBox.width < 0.01 || currentBox.height < 0.01) {
      setIsDrawing(false);
      setCurrentBox(null);
      return;
    }
    
    const newLabel = {
      id: Date.now(),
      class: selectedClass, // 현재 선택된 클래스 사용
      className: yoloClasses[selectedClass],
      x: currentBox.x,
      y: currentBox.y,
      width: currentBox.width,
      height: currentBox.height,
      confidence: 1.0
    };
    
    setLabels(prev => [...prev, newLabel]);
    setIsDrawing(false);
    setCurrentBox(null);
    setStartPoint(null);
  };

  // 라벨 삭제
  const deleteLabel = (labelId) => {
    setLabels(prev => prev.filter(label => label.id !== labelId));
    setSelectedLabel(null);
  };

  // 라벨 클래스 변경
  const updateLabelClass = (labelId, newClass) => {
    setLabels(prev => prev.map(label => 
      label.id === labelId 
        ? { ...label, class: newClass, className: yoloClasses[newClass] }
        : label
    ));
  };

  // YOLO 형식으로 저장
  const saveLabels = () => {
    if (!currentImage || labels.length === 0) {
      alert('저장할 라벨이 없습니다.');
      return;
    }
    
    const yoloFormat = labels.map(label => 
      `${label.class} ${label.x.toFixed(6)} ${label.y.toFixed(6)} ${label.width.toFixed(6)} ${label.height.toFixed(6)}`
    ).join('\n');
    
    const filename = currentImage.name.replace(/\.[^/.]+$/, '.txt');
    const blob = new Blob([yoloFormat], { type: 'text/plain' });
    const url = URL.createObjectURL(blob);
    
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    a.click();
    
    URL.revokeObjectURL(url);
  };

  // 이미지 네비게이션
  const goToPrevImage = () => {
    if (currentImageIndex > 0) {
      // 현재 라벨 저장
      if (currentImage) {
        setImageLabels(prev => ({
          ...prev,
          [currentImage.id]: labels
        }));
      }
      
      const newIndex = currentImageIndex - 1;
      const newImage = images[newIndex];
      setCurrentImageIndex(newIndex);
      setCurrentImage(newImage);
      
      // 저장된 라벨이 있으면 불러오기, 없으면 빈 배열
      setLabels(imageLabels[newImage.id] || []);
      setSelectedLabel(null);
    }
  };

  const goToNextImage = () => {
    if (currentImageIndex < images.length - 1) {
      // 현재 라벨 저장
      if (currentImage) {
        setImageLabels(prev => ({
          ...prev,
          [currentImage.id]: labels
        }));
      }
      
      const newIndex = currentImageIndex + 1;
      const newImage = images[newIndex];
      setCurrentImageIndex(newIndex);
      setCurrentImage(newImage);
      
      // 저장된 라벨이 있으면 불러오기, 없으면 빈 배열
      setLabels(imageLabels[newImage.id] || []);
      setSelectedLabel(null);
    }
  };

  // 캔버스 그리기
  useEffect(() => {
    if (!canvasRef.current || !currentImage) return;
    
    const canvas = canvasRef.current;
    const ctx = canvas.getContext('2d');
    
    // 캔버스 크기 설정
    canvas.width = currentImage.width;
    canvas.height = currentImage.height;
    
    // 이미지 그리기
    const img = new Image();
    img.onload = () => {
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(img, 0, 0);
      
      // 라벨 그리기
      [...labels, currentBox].filter(Boolean).forEach((label, index) => {
        const isSelected = selectedLabel && selectedLabel.id === label.id;
        const isCurrent = label === currentBox;
        
        ctx.strokeStyle = isSelected ? '#ff0000' : isCurrent ? '#00ff00' : '#ffff00';
        ctx.lineWidth = 2;
        ctx.fillStyle = isSelected ? 'rgba(255,0,0,0.1)' : isCurrent ? 'rgba(0,255,0,0.1)' : 'rgba(255,255,0,0.1)';
        
        const x = (label.x - label.width / 2) * canvas.width;
        const y = (label.y - label.height / 2) * canvas.height;
        const width = label.width * canvas.width;
        const height = label.height * canvas.height;
        
        ctx.fillRect(x, y, width, height);
        ctx.strokeRect(x, y, width, height);
        
        // 라벨 텍스트
        if (!isCurrent) {
          ctx.fillStyle = '#ffffff';
          ctx.font = '12px Arial';
          ctx.fillText(
            `${label.className || yoloClasses[label.class]} (${(label.confidence * 100).toFixed(1)}%)`,
            x,
            y - 5
          );
        }
      });
    };
    img.src = currentImage.data;
  }, [currentImage, labels, currentBox, selectedLabel]);

  // 카메라 설정 모달
  const CameraSettingsModal = () => (
    <div className="fixed inset-0 bg-black bg-opacity-50 flex items-center justify-center z-50">
      <div className="bg-gray-800 rounded-lg p-6 w-96 max-w-full mx-4">
        <div className="flex items-center justify-between mb-4">
          <h3 className="text-lg font-semibold">카메라 설정</h3>
          <button
            onClick={() => setShowSettings(false)}
            className="text-gray-400 hover:text-white"
          >
            <X size={20} />
          </button>
        </div>
        
        <div className="space-y-4">
          {/* 카메라 디바이스 선택 */}
          <div>
            <label className="block text-sm font-medium mb-1">카메라 디바이스</label>
            <select
              value={cameraSettings.deviceId}
              onChange={(e) => setCameraSettings(prev => ({ ...prev, deviceId: e.target.value }))}
              className="w-full p-2 bg-gray-700 border border-gray-600 rounded"
            >
              <option value="">기본 카메라</option>
              {availableDevices.map(device => (
                <option key={device.deviceId} value={device.deviceId}>
                  {device.label || `카메라 ${device.deviceId.slice(0, 8)}`}
                </option>
              ))}
            </select>
          </div>
          
          {/* 해상도 설정 */}
          <div>
            <label className="block text-sm font-medium mb-1">해상도</label>
            <select
              value={cameraSettings.resolution}
              onChange={(e) => setCameraSettings(prev => ({ ...prev, resolution: e.target.value }))}
              className="w-full p-2 bg-gray-700 border border-gray-600 rounded"
            >
              <option value="320x240">320x240</option>
              <option value="640x480">640x480</option>
              <option value="800x600">800x600</option>
              <option value="1024x768">1024x768</option>
              <option value="1280x720">1280x720 (HD)</option>
              <option value="1920x1080">1920x1080 (Full HD)</option>
            </select>
          </div>
          
          {/* 프레임레이트 설정 */}
          <div>
            <label className="block text-sm font-medium mb-1">프레임레이트 (FPS)</label>
            <select
              value={cameraSettings.frameRate}
              onChange={(e) => setCameraSettings(prev => ({ ...prev, frameRate: parseInt(e.target.value) }))}
              className="w-full p-2 bg-gray-700 border border-gray-600 rounded"
            >
              <option value={15}>15 FPS</option>
              <option value={24}>24 FPS</option>
              <option value={30}>30 FPS</option>
              <option value={60}>60 FPS</option>
            </select>
          </div>
          
          {/* 카메라 방향 (모바일) */}
          <div>
            <label className="block text-sm font-medium mb-1">카메라 방향</label>
            <select
              value={cameraSettings.facingMode}
              onChange={(e) => setCameraSettings(prev => ({ ...prev, facingMode: e.target.value }))}
              className="w-full p-2 bg-gray-700 border border-gray-600 rounded"
            >
              <option value="user">전면 카메라</option>
              <option value="environment">후면 카메라</option>
            </select>
          </div>
        </div>
        
        <div className="flex gap-3 mt-6">
          <button
            onClick={applyCameraSettings}
            className="flex-1 bg-blue-600 hover:bg-blue-700 px-4 py-2 rounded-lg"
          >
            적용
          </button>
          <button
            onClick={() => setShowSettings(false)}
            className="px-4 py-2 bg-gray-600 hover:bg-gray-700 rounded-lg"
          >
            취소
          </button>
        </div>
      </div>
    </div>
  );

  return (
    <div className="min-h-screen bg-gray-900 text-white p-4">
      <div className="max-w-7xl mx-auto">
        {/* 헤더 */}
        <div className="mb-6">
          <h1 className="text-3xl font-bold mb-4">AI 오토 라벨링 도구</h1>
          
          {/* 탭 네비게이션 */}
          <div className="flex gap-2 mb-4">
            <button
              onClick={() => setCurrentTab('camera')}
              className={`flex items-center gap-2 px-4 py-2 rounded-lg ${
                currentTab === 'camera' ? 'bg-blue-600' : 'bg-gray-600 hover:bg-gray-700'
              }`}
            >
              <Camera size={20} />
              카메라
            </button>
            <button
              onClick={() => setCurrentTab('labeling')}
              className={`flex items-center gap-2 px-4 py-2 rounded-lg ${
                currentTab === 'labeling' ? 'bg-blue-600' : 'bg-gray-600 hover:bg-gray-700'
              }`}
            >
              <Monitor size={20} />
              라벨링
            </button>
          </div>
        </div>

        {/* 카메라 탭 */}
        {currentTab === 'camera' && (
          <div className="grid grid-cols-1 lg:grid-cols-4 gap-6">
            {/* 카메라 영역 */}
            <div className="lg:col-span-3">
              <div className="bg-gray-800 rounded-lg p-4">
                <div className="flex items-center justify-between mb-4">
                  <h2 className="text-xl font-semibold">카메라 스트리밍</h2>
                  <div className="flex gap-2">
                    <button
                      onClick={() => setShowSettings(true)}
                      className="flex items-center gap-2 px-3 py-2 bg-gray-600 hover:bg-gray-700 rounded-lg"
                    >
                      <Settings size={16} />
                      설정
                    </button>
                    <button
                      onClick={isStreaming ? stopCamera : startCamera}
                      className={`flex items-center gap-2 px-4 py-2 rounded-lg ${
                        isStreaming ? 'bg-red-600 hover:bg-red-700' : 'bg-green-600 hover:bg-green-700'
                      }`}
                    >
                      {isStreaming ? <Pause size={20} /> : <Play size={20} />}
                      {isStreaming ? '정지' : '시작'}
                    </button>
                  </div>
                </div>
                
                <div className="relative bg-black rounded-lg overflow-hidden" style={{ minHeight: '400px' }}>
                  {isStreaming ? (
                    <video
                      ref={videoRef}
                      autoPlay
                      playsInline
                      className="w-full h-auto"
                    />
                  ) : (
                    <div className="flex items-center justify-center h-96 text-gray-400">
                      <div className="text-center">
                        <Camera size={48} className="mx-auto mb-4 opacity-50" />
                        <p>카메라를 시작해주세요</p>
                      </div>
                    </div>
                  )}
                  
                  {/* 캡쳐 버튼 (스트리밍 중일 때) */}
                  {isStreaming && (
                    <div className="absolute bottom-4 left-1/2 transform -translate-x-1/2">
                      <button
                        onClick={captureImage}
                        className="bg-white text-black hover:bg-gray-200 rounded-full p-4 shadow-lg"
                      >
                        <Camera size={24} />
                      </button>
                    </div>
                  )}
                </div>
              </div>
            </div>

            {/* 카메라 컨트롤 사이드바 */}
            <div className="bg-gray-800 rounded-lg p-4">
              <h3 className="text-lg font-semibold mb-4">카메라 정보</h3>
              
              <div className="space-y-3 text-sm">
                <div className="p-3 bg-gray-700 rounded">
                  <div className="font-medium mb-1">상태</div>
                  <div className={`${isStreaming ? 'text-green-400' : 'text-red-400'}`}>
                    {isStreaming ? '스트리밍 중' : '정지됨'}
                  </div>
                </div>
                
                <div className="p-3 bg-gray-700 rounded">
                  <div className="font-medium mb-1">해상도</div>
                  <div className="text-gray-300">{cameraSettings.resolution}</div>
                </div>
                
                <div className="p-3 bg-gray-700 rounded">
                  <div className="font-medium mb-1">프레임레이트</div>
                  <div className="text-gray-300">{cameraSettings.frameRate} FPS</div>
                </div>
                
                <div className="p-3 bg-gray-700 rounded">
                  <div className="font-medium mb-1">총 캡쳐</div>
                  <div className="text-gray-300">{images.length}개</div>
                </div>
              </div>

              {/* 파일 업로드 */}
              <div className="mt-6">
                <label className="block w-full text-center px-4 py-3 bg-purple-600 hover:bg-purple-700 rounded-lg cursor-pointer border-2 border-dashed border-purple-400">
                  <Upload size={20} className="mx-auto mb-2" />
                  이미지 파일 업로드
                  <input
                    type="file"
                    multiple
                    accept="image/*"
                    onChange={handleFileUpload}
                    className="hidden"
                  />
                </label>
              </div>
            </div>
          </div>
        )}

        {/* 라벨링 탭 */}
        {currentTab === 'labeling' && (
          <div className="grid grid-cols-1 lg:grid-cols-4 gap-6">
            {/* 메인 이미지 영역 */}
            <div className="lg:col-span-3">
              <div className="bg-gray-800 rounded-lg p-4">
                {/* 컨트롤 버튼들 */}
                <div className="flex flex-wrap gap-3 mb-4">
                  {/* 재추론 버튼 */}
                  <button
                    onClick={runAIInference}
                    disabled={!currentImage}
                    className="flex items-center gap-2 px-4 py-2 bg-orange-600 hover:bg-orange-700 rounded-lg disabled:bg-gray-600"
                  >
                    🤖 재추론
                  </button>
                  
                  {/* 저장 */}
                  <button
                    onClick={saveLabels}
                    disabled={!currentImage || labels.length === 0}
                    className="flex items-center gap-2 px-4 py-2 bg-yellow-600 hover:bg-yellow-700 rounded-lg disabled:bg-gray-600"
                  >
                    <Save size={20} />
                    라벨 저장
                  </button>
                  
                  {/* 드로잉 모드 */}
                  <div className="flex gap-2">
                    <button
                      onClick={() => setDrawMode('box')}
                      className={`flex items-center gap-2 px-3 py-2 rounded ${
                        drawMode === 'box' ? 'bg-blue-600' : 'bg-gray-600'
                      }`}
                    >
                      <Square size={16} />
                      박스 그리기
                    </button>
                    <button
                      onClick={() => setDrawMode('move')}
                      className={`flex items-center gap-2 px-3 py-2 rounded ${
                        drawMode === 'move' ? 'bg-blue-600' : 'bg-gray-600'
                      }`}
                    >
                      <Move size={16} />
                      선택/이동
                    </button>
                  </div>
                </div>
                
                {/* 클래스 선택 (박스 그리기 모드일 때만 표시) */}
                {drawMode === 'box' && (
                  <div className="mb-4 p-3 bg-gray-700 rounded-lg">
                    <label className="block text-sm font-medium mb-2">
                      새 박스 클래스: <span className="text-blue-400">{yoloClasses[selectedClass]}</span>
                    </label>
                    <select
                      value={selectedClass}
                      onChange={(e) => setSelectedClass(parseInt(e.target.value))}
                      className="w-full p-2 bg-gray-600 border border-gray-500 rounded text-sm"
                    >
                      {yoloClasses.map((className, index) => (
                        <option key={index} value={index}>
                          {index}: {className}
                        </option>
                      ))}
                    </select>
                    <p className="text-xs text-gray-400 mt-1">
                      마우스로 드래그해서 박스를 그리면 이 클래스로 저장됩니다
                    </p>
                  </div>
                )}
                
                {/* 이미지 네비게이션 */}
                {images.length > 0 && (
                  <div className="flex items-center justify-between mb-4">
                    <button
                      onClick={goToPrevImage}
                      disabled={currentImageIndex === 0}
                      className="flex items-center gap-2 px-3 py-1 bg-gray-600 hover:bg-gray-700 rounded disabled:bg-gray-700"
                    >
                      <ChevronLeft size={16} />
                      이전
                    </button>
                    
                    <span className="text-sm">
                      {currentImageIndex + 1} / {images.length}
                      {currentImage && ` - ${currentImage.name}`}
                    </span>
                    
                    <button
                      onClick={goToNextImage}
                      disabled={currentImageIndex === images.length - 1}
                      className="flex items-center gap-2 px-3 py-1 bg-gray-600 hover:bg-gray-700 rounded disabled:bg-gray-700"
                    >
                      다음
                      <ChevronRight size={16} />
                    </button>
                  </div>
                )}
                
                {/* 이미지 표시 영역 */}
                <div className="relative bg-black rounded-lg overflow-hidden" style={{ minHeight: '400px' }}>
                  {currentImage ? (
                    <canvas
                      ref={canvasRef}
                      className="w-full h-auto cursor-crosshair"
                      onMouseDown={handleMouseDown}
                      onMouseMove={handleMouseMove}
                      onMouseUp={handleMouseUp}
                      onMouseLeave={handleMouseUp}
                    />
                  ) : (
                    <div className="flex items-center justify-center h-96 text-gray-400">
                      <div className="text-center">
                        <Monitor size={48} className="mx-auto mb-4 opacity-50" />
                        <p>라벨링할 이미지를 선택해주세요</p>
                        <p className="text-sm mt-2">카메라 탭에서 이미지를 캡쳐하거나 파일을 업로드하세요</p>
                      </div>
                    </div>
                  )}
                </div>
              </div>
            </div>

            {/* 라벨 관리 사이드바 */}
            <div className="bg-gray-800 rounded-lg p-4">
              <h3 className="text-lg font-semibold mb-4">라벨 관리</h3>
              
              {/* 그리기 모드 상태 표시 */}
              <div className="mb-4 p-3 bg-gray-700 rounded-lg">
                <div className="text-sm font-medium mb-2">현재 모드</div>
                <div className={`text-sm ${drawMode === 'box' ? 'text-green-400' : 'text-blue-400'}`}>
                  {drawMode === 'box' ? '🎯 박스 그리기' : '👆 선택/이동'}
                </div>
                {drawMode === 'box' && (
                  <div className="text-xs text-gray-400 mt-1">
                    클래스: {yoloClasses[selectedClass]}
                  </div>
                )}
              </div>
              
              {labels.length === 0 ? (
                <div className="text-gray-400 text-sm">
                  <p>라벨이 없습니다</p>
                  {drawMode === 'box' && (
                    <p className="mt-2 text-xs">
                      이미지 위에서 마우스로<br/>
                      드래그해서 박스를 그려보세요
                    </p>
                  )}
                </div>
              ) : (
                <div className="space-y-3">
                  {labels.map((label, index) => (
                    <div
                      key={label.id}
                      className={`p-3 border rounded-lg cursor-pointer transition-all ${
                        selectedLabel?.id === label.id 
                          ? 'border-red-500 bg-red-900/20 shadow-lg' 
                          : 'border-gray-600 hover:border-gray-500'
                      }`}
                      onClick={() => setSelectedLabel(selectedLabel?.id === label.id ? null : label)}
                    >
                      <div className="flex items-center justify-between mb-2">
                        <span className="text-sm font-medium">#{index + 1}</span>
                        <div className="flex gap-1">
                          {selectedLabel?.id === label.id && (
                            <span className="text-xs text-red-400">선택됨</span>
                          )}
                          <button
                            onClick={(e) => {
                              e.stopPropagation();
                              deleteLabel(label.id);
                            }}
                            className="text-red-400 hover:text-red-300 ml-2"
                            title="라벨 삭제"
                          >
                            <Trash2 size={16} />
                          </button>
                        </div>
                      </div>
                      
                      <select
                        value={label.class}
                        onChange={(e) => updateLabelClass(label.id, parseInt(e.target.value))}
                        className="w-full mb-2 p-1 text-xs bg-gray-700 border border-gray-600 rounded focus:border-blue-500"
                        onClick={(e) => e.stopPropagation()}
                      >
                        {yoloClasses.map((className, index) => (
                          <option key={index} value={index}>
                            {index}: {className}
                          </option>
                        ))}
                      </select>
                      
                      <div className="text-xs text-gray-400 space-y-1">
                        <div>신뢰도: {(label.confidence * 100).toFixed(1)}%</div>
                        <div>중심: ({label.x.toFixed(3)}, {label.y.toFixed(3)})</div>
                        <div>크기: {label.width.toFixed(3)} × {label.height.toFixed(3)}</div>
                      </div>
                    </div>
                  ))}
                </div>
              )}
              
              {/* 라벨 통계 */}
              {labels.length > 0 && (
                <div className="mt-6 p-3 bg-gray-700 rounded-lg">
                  <h4 className="text-sm font-medium mb-2">통계</h4>
                  <div className="text-xs text-gray-300 space-y-1">
                    <div>총 라벨: {labels.length}개</div>
                    <div>
                      클래스별:
                      {Object.entries(
                        labels.reduce((acc, label) => {
                          acc[label.className] = (acc[label.className] || 0) + 1;
                          return acc;
                        }, {})
                      ).map(([className, count]) => (
                        <div key={className} className="ml-2">
                          • {className}: {count}개
                        </div>
                      ))}
                    </div>
                  </div>
                </div>
              )}
              
              {/* 사용법 안내 */}
              <div className="mt-6 p-3 bg-blue-900/20 border border-blue-600/30 rounded-lg">
                <h4 className="text-sm font-medium mb-2 text-blue-400">💡 사용법</h4>
                <div className="text-xs text-gray-300 space-y-1">
                  <div>• <strong>박스 그리기:</strong> 드래그로 박스 생성</div>
                  <div>• <strong>선택/이동:</strong> 박스 클릭해서 선택</div>
                  <div>• <strong>클래스 변경:</strong> 드롭다운으로 수정</div>
                  <div>• <strong>삭제:</strong> 휴지통 아이콘 클릭</div>
                </div>
              </div>
            </div>
          </div>
        )}

        {/* 카메라 설정 모달 */}
        {showSettings && <CameraSettingsModal />}
      </div>
    </div>
  );
};

export default AutoLabelingApp;