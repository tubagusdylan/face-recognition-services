import asyncio
import threading
import httpx
import main
from app.api import endpoints


def test_inference_does_not_block_health_and_serializes_model_access(monkeypatch):
    async def scenario():
        monkeypatch.setattr(endpoints, "inference_slot", asyncio.Semaphore(1))
        started = threading.Event()
        release = threading.Event()
        calls = []
        def slow_model():
            calls.append("started")
            started.set()
            assert release.wait(3)
            return "done"
        first = asyncio.create_task(endpoints.run_inference(slow_model))
        try:
            for _ in range(100):
                if started.is_set():
                    break
                await asyncio.sleep(0.01)
            assert started.is_set()
            second = asyncio.create_task(endpoints.run_inference(slow_model))
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://test") as client:
                response = await asyncio.wait_for(client.get("/health"), timeout=0.5)
            assert response.status_code == 200
            assert calls == ["started"]
        finally:
            release.set()
            await first
        assert await second == "done"
        assert len(calls) == 2
    asyncio.run(scenario())


def test_business_rejection_is_logged_without_payload(caplog):
    from app.utils.errors import FaceNotFoundError
    async def check():
        class Request:
            method = "POST"
            url = type("URL", (), {"path": "/verify-face"})()
        response = await main.face_api_exception_handler(Request(), FaceNotFoundError())
        assert response.status_code == 400
    asyncio.run(check())
    assert "reason_code=no_face" in caplog.text
