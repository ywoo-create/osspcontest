import asyncio
import random
from fastapi import FastAPI, WebSocket, WebSocketDisconnect

app = FastAPI()

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    print("리액트 클라이언트 연결됨!")

    try:
        while True:
            # 리액트에서 보낸 오디오 데이터(또는 테스트 신호) 수신
            data = await websocket.receive_text()
            print(f"리액트로부터 들어온 요청: {data}")

            # YAMNet AI 대신 임시 처리 지연시간(0.5초) 부여
            await asyncio.sleep(0.5)

            # 임시 더미 분석 결과 생성 (추후 YAMNet으로 교체되는 영역)
            mock_results = [
                {"sound": "실내 알림음", "confidence": "94.2%", "risk": "관심", "action": "초인종 소리를 확인하세요."},
                {"sound": "실외 경고음", "confidence": "88.1%", "risk": "주의", "action": "주변에 차량이 있는지 살피세요."},
                {"sound": "긴급 경보음", "confidence": "96.5%", "risk": "위험", "action": "화재 경보 발생! 신속히 대피하세요."}
            ]
            response = random.choice(mock_results)

            # 분석 결과를 리액트로 전송
            await websocket.send_json(response)

    except WebSocketDisconnect:
        print("리액트 클라이언트 연결 종료")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)