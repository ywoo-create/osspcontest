import threading
import time
import urllib.request
import webbrowser

import uvicorn


URL = "http://127.0.0.1:8000"


def open_browser_when_ready():
    # YAMNet을 처음 받는 경우 시간이 걸릴 수 있으므로
    # 실제 /health 응답이 올 때까지 기다렸다가 브라우저를 엽니다.
    deadline = time.time() + 180

    while time.time() < deadline:
        try:
            with urllib.request.urlopen(
                f"{URL}/health",
                timeout=1.0,
            ) as response:
                if response.status == 200:
                    webbrowser.open(URL)
                    return
        except Exception:
            time.sleep(1.0)

    print(
        "[SoundAlert] 브라우저 자동 열기 시간 초과. "
        f"직접 {URL} 을 열어주세요."
    )


if __name__ == "__main__":
    threading.Thread(
        target=open_browser_when_ready,
        daemon=True,
    ).start()

    uvicorn.run(
        "backend.main:app",
        host="127.0.0.1",
        port=8000,
        log_level="info",
    )
