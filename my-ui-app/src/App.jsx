import React, { useState, useEffect, useRef } from 'react';

export default function App() {
  const [connectionStatus, setConnectionStatus] = useState("서버 연결 시도 중...");
  const [aiResult, setAiResult] = useState(null);
  const socketRef = useRef(null);

  useEffect(() => {
    // 1. FastAPI 웹소켓 서버에 연결
    const ws = new WebSocket("ws://127.0.0.1:8000/ws");
    socketRef.current = ws;

    ws.onopen = () => {
      setConnectionStatus("웹소켓 연결 성공 (FastAPI 서버 연동 완료)");
    };

    ws.onmessage = (event) => {
      // 2. 서버에서 보낸 JSON 형태의 분석 결과를 수신
      const data = JSON.parse(event.data);
      setAiResult(data);
    };

    ws.onclose = () => {
      setConnectionStatus("서버 연결 종료됨");
    };

    ws.onerror = (error) => {
      console.error("웹소켓 에러:", error);
      setConnectionStatus("서버 연결 실패 (FastAPI 서버가 켜져 있는지 확인하세요)");
    };

    return () => {
      ws.close();
    };
  }, []);

  // 더미 소리 데이터 보내는 테스트 버튼 함수
  const handleSendAudioChunk = () => {
    if (socketRef.current && socketRef.current.readyState === WebSocket.OPEN) {
      // 추후 실제 마이크에서 추출한 바이너리/Float32Array 데이터를 보낼 위치
      socketRef.current.send("mock_audio_chunk_bytes");
    }
  };

  return (
    <div style={{ maxWidth: '600px', margin: '30px auto', padding: '24px', fontFamily: 'sans-serif', border: '1px solid #ddd', borderRadius: '12px' }}>
      <h2 style={{ textAlign: 'center' }}>실시간 오디오 분석 모듈 (웹소켓 테스트)</h2>
      
      {/* 연결 상태 */}
      <div style={{ padding: '12px', borderRadius: '6px', backgroundColor: '#f5f5f5', textAlign: 'center', marginBottom: '20px' }}>
        <strong>연결 상태: </strong> {connectionStatus}
      </div>

      {/* 분석 요청 버튼 */}
      <div style={{ textAlign: 'center', marginBottom: '24px' }}>
        <button 
          onClick={handleSendAudioChunk}
          style={{ padding: '12px 24px', fontSize: '15px', backgroundColor: '#1976d2', color: '#fff', border: 'none', borderRadius: '6px', cursor: 'pointer' }}
        >
          오디오 조각 서버로 전송 (소리 감지 연출)
        </button>
      </div>

      {/* 서버 수신 결과 */}
      {aiResult && (
        <fieldset style={{ border: '2px solid #2196f3', borderRadius: '8px', padding: '16px', backgroundColor: '#e3f2fd' }}>
          <legend style={{ padding: '0 8px', fontWeight: 'bold', color: '#1976d2' }}>FastAPI 실시간 수신 결과</legend>
          <p><strong>감지 소리:</strong> {aiResult.sound}</p>
          <p><strong>신뢰도:</strong> {aiResult.confidence}</p>
          <p><strong>위험도:</strong> <span style={{ color: aiResult.risk === '위험' ? 'red' : 'orange' }}>{aiResult.risk}</span></p>
          <p><strong>추천 행동:</strong> {aiResult.action}</p>
        </fieldset>
      )}
    </div>
  );
}