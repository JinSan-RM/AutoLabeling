import React, { useState, useRef, useEffect } from 'react';
import { Upload, Eye, Download } from 'lucide-react';

const YOLOLabelVisualizer = () => {
  const [image, setImage] = useState(null);
  const [labels, setLabels] = useState([]);
  const [imageLoaded, setImageLoaded] = useState(false);
  const canvasRef = useRef(null);
  const imageRef = useRef(null);

  // 기본 라벨 데이터 (업로드된 파일)
  const defaultLabels = `21 0.495365 0.809530 0.044537 0.163046
21 0.600669 0.322826 0.067823 0.137565
22 0.616352 0.507129 0.072894 0.181120
21 0.855357 0.894660 0.092642 0.210227
18 0.716576 0.721444 0.071083 0.370363
21 0.640355 0.944128 0.092436 0.110498
22 0.571040 0.118341 0.100064 0.236297
22 0.580443 0.674686 0.062218 0.192401
22 0.590310 0.832731 0.111280 0.166337
22 0.560241 0.912785 0.086302 0.150289
18 0.516694 0.954598 0.112111 0.090803
21 0.756625 0.675245 0.044560 0.155770`;

  // YOLO 클래스 (시각화용)
  const yoloClasses = [
    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
    'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat',
    'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack'
  ];

  // 클래스별 색상 
  const getClassColor = (classId) => {
    const colors = [
      '#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FECA57', 
      '#FF9FF3', '#54A0FF', '#5F27CD', '#00D2D3', '#FF9F43',
      '#48CAE4', '#FFD60A', '#003566', '#BC6C25', '#2D6A4F',
      '#8B5CF6', '#EF4444', '#F59E0B', '#10B981', '#3B82F6',
      '#8B5A2B', '#7C3AED', '#DC2626', '#059669', '#1D4ED8'
    ];
    return colors[classId % colors.length];
  };

  // 라벨 데이터 파싱
  const parseLabels = (labelText) => {
    if (!labelText.trim()) return [];
    
    return labelText.trim().split('\n').map((line, index) => {
      const parts = line.trim().split(/\s+/);
      if (parts.length !== 5) return null;
      
      const [classId, xCenter, yCenter, width, height] = parts.map(Number);
      return {
        id: index,
        classId,
        className: yoloClasses[classId] || `Class_${classId}`,
        xCenter,
        yCenter,
        width,
        height,
        color: getClassColor(classId)
      };
    }).filter(Boolean);
  };

  // 이미지 업로드 처리
  const handleImageUpload = (event) => {
    const file = event.target.files[0];
    if (file) {
      const reader = new FileReader();
      reader.onload = (e) => {
        setImage(e.target.result);
        setImageLoaded(false);
      };
      reader.readAsDataURL(file);
    }
  };

  // 라벨 텍스트 변경 처리
  const handleLabelsChange = (event) => {
    const labelText = event.target.value;
    const parsedLabels = parseLabels(labelText);
    setLabels(parsedLabels);
  };

  // 캔버스에 라벨 그리기
  const drawLabels = () => {
    const canvas = canvasRef.current;
    const img = imageRef.current;
    
    if (!canvas || !img || !imageLoaded) return;

    const ctx = canvas.getContext('2d');
    
    // 캔버스 크기를 이미지에 맞게 조정
    canvas.width = img.naturalWidth;
    canvas.height = img.naturalHeight;
    
    // 이미지 그리기
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(img, 0, 0);

    // 라벨 박스 그리기
    labels.forEach((label, index) => {
      const { classId, className, xCenter, yCenter, width, height, color } = label;
      
      // YOLO 좌표를 픽셀 좌표로 변환
      const centerX = xCenter * canvas.width;
      const centerY = yCenter * canvas.height;
      const boxWidth = width * canvas.width;
      const boxHeight = height * canvas.height;
      
      // 박스 좌상단 좌표 계산
      const x = centerX - boxWidth / 2;
      const y = centerY - boxHeight / 2;

      // 박스 그리기
      ctx.strokeStyle = color;
      ctx.fillStyle = color + '20'; // 20% 투명도
      ctx.lineWidth = 3;
      
      ctx.fillRect(x, y, boxWidth, boxHeight);
      ctx.strokeRect(x, y, boxWidth, boxHeight);
      
      // 라벨 텍스트 배경
      const text = `${index + 1}. ${className} (${classId})`;
      ctx.font = 'bold 16px Arial';
      const textMetrics = ctx.measureText(text);
      const textWidth = textMetrics.width;
      const textHeight = 20;
      
      // 텍스트 배경 박스
      ctx.fillStyle = color;
      ctx.fillRect(x, y - textHeight - 4, textWidth + 8, textHeight + 4);
      
      // 텍스트
      ctx.fillStyle = '#FFFFFF';
      ctx.fillText(text, x + 4, y - 6);
      
      // 중심점 표시
      ctx.fillStyle = '#FF0000';
      ctx.beginPath();
      ctx.arc(centerX, centerY, 4, 0, 2 * Math.PI);
      ctx.fill();
    });
  };

  // 이미지 로드 완료 시
  const handleImageLoad = () => {
    setImageLoaded(true);
  };

  // 이미지나 라벨이 변경될 때마다 다시 그리기
  useEffect(() => {
    if (imageLoaded) {
      drawLabels();
    }
  }, [imageLoaded, labels]);

  // 초기 라벨 설정
  useEffect(() => {
    const parsedLabels = parseLabels(defaultLabels);
    setLabels(parsedLabels);
  }, []);

  return (
    <div className="max-w-6xl mx-auto p-6 bg-gray-50 min-h-screen">
      <div className="bg-white rounded-lg shadow-lg p-6">
        <h1 className="text-3xl font-bold text-gray-800 mb-6 flex items-center gap-3">
          <Eye className="text-blue-600" />
          YOLO 라벨링 시각화 도구
        </h1>

        {/* 이미지 업로드 */}
        <div className="mb-6">
          <label className="block text-sm font-medium text-gray-700 mb-2">
            이미지 업로드
          </label>
          <div className="flex items-center gap-4">
            <label className="flex items-center gap-2 px-4 py-2 bg-blue-600 text-white rounded-lg cursor-pointer hover:bg-blue-700">
              <Upload size={20} />
              이미지 선택
              <input
                type="file"
                accept="image/*"
                onChange={handleImageUpload}
                className="hidden"
              />
            </label>
            {image && (
              <span className="text-sm text-gray-600">
                ✓ 이미지가 업로드되었습니다
              </span>
            )}
          </div>
        </div>

        {/* 라벨 입력 */}
        <div className="mb-6">
          <label className="block text-sm font-medium text-gray-700 mb-2">
            YOLO 라벨 데이터 (class_id x_center y_center width height)
          </label>
          <textarea
            defaultValue={defaultLabels}
            onChange={handleLabelsChange}
            className="w-full h-40 p-3 border border-gray-300 rounded-lg font-mono text-sm"
            placeholder="YOLO 형식의 라벨 데이터를 입력하세요..."
          />
          <p className="text-xs text-gray-500 mt-1">
            총 {labels.length}개의 라벨이 파싱되었습니다
          </p>
        </div>

        {/* 시각화 영역 */}
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          {/* 캔버스 영역 */}
          <div className="lg:col-span-2">
            <h3 className="text-lg font-semibold mb-3">라벨링 시각화</h3>
            <div className="border border-gray-300 rounded-lg overflow-hidden bg-gray-100">
              {image ? (
                <div className="relative">
                  <img
                    ref={imageRef}
                    src={image}
                    alt="Uploaded"
                    onLoad={handleImageLoad}
                    className="hidden"
                  />
                  <canvas
                    ref={canvasRef}
                    className="w-full h-auto max-h-96 object-contain"
                  />
                </div>
              ) : (
                <div className="flex items-center justify-center h-64 text-gray-500">
                  <div className="text-center">
                    <Upload size={48} className="mx-auto mb-4 opacity-50" />
                    <p>이미지를 업로드해주세요</p>
                  </div>
                </div>
              )}
            </div>
          </div>

          {/* 라벨 정보 사이드바 */}
          <div>
            <h3 className="text-lg font-semibold mb-3">라벨 정보</h3>
            <div className="space-y-3 max-h-96 overflow-y-auto">
              {labels.length === 0 ? (
                <p className="text-gray-500">라벨이 없습니다</p>
              ) : (
                labels.map((label, index) => (
                  <div
                    key={label.id}
                    className="p-3 border rounded-lg bg-gray-50"
                    style={{ borderLeftColor: label.color, borderLeftWidth: '4px' }}
                  >
                    <div className="flex items-center justify-between mb-2">
                      <span className="font-semibold text-sm">#{index + 1}</span>
                      <span 
                        className="px-2 py-1 rounded text-xs text-white font-medium"
                        style={{ backgroundColor: label.color }}
                      >
                        Class {label.classId}
                      </span>
                    </div>
                    <div className="text-xs text-gray-600 space-y-1">
                      <div><strong>클래스:</strong> {label.className}</div>
                      <div><strong>중심:</strong> ({label.xCenter.toFixed(3)}, {label.yCenter.toFixed(3)})</div>
                      <div><strong>크기:</strong> {label.width.toFixed(3)} × {label.height.toFixed(3)}</div>
                      <div><strong>면적:</strong> {(label.width * label.height * 100).toFixed(2)}%</div>
                    </div>
                  </div>
                ))
              )}
            </div>

            {/* 통계 */}
            {labels.length > 0 && (
              <div className="mt-6 p-4 bg-blue-50 rounded-lg">
                <h4 className="font-semibold text-sm mb-2">📊 통계</h4>
                <div className="text-xs space-y-1">
                  <div>총 라벨: <strong>{labels.length}개</strong></div>
                  <div>클래스 종류: <strong>{new Set(labels.map(l => l.classId)).size}개</strong></div>
                  <div>
                    평균 박스 크기: <strong>
                      {(labels.reduce((sum, l) => sum + l.width * l.height, 0) / labels.length * 100).toFixed(2)}%
                    </strong>
                  </div>
                </div>
              </div>
            )}
          </div>
        </div>

        {/* 사용법 안내 */}
        <div className="mt-8 p-4 bg-yellow-50 border border-yellow-200 rounded-lg">
          <h4 className="font-semibold text-sm mb-2">💡 사용법</h4>
          <ul className="text-xs text-gray-600 space-y-1">
            <li>• 이미지를 업로드하고 라벨 데이터를 입력하세요</li>
            <li>• 각 박스는 고유한 색상으로 표시됩니다</li>
            <li>• 빨간 점은 박스의 중심점을 나타냅니다</li>
            <li>• 박스 위의 숫자는 라벨 순서와 클래스 ID입니다</li>
          </ul>
        </div>
      </div>
    </div>
  );
};

export default YOLOLabelVisualizer;