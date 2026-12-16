import asyncio
import os.path
import re
import mimetypes

import uvicorn
from fastapi import FastAPI, Depends, HTTPException, Request
from starlette.background import BackgroundTasks

from starlette.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from minio.error import MinioException, S3Error
from urllib3.exceptions import HTTPError

from knowledge.utils.client.storage_clients import StorageClients
from starlette.responses import StreamingResponse
from starlette.staticfiles import StaticFiles

from knowledge.core.deps import get_query_service
from knowledge.core.paths import get_front_page_dir
from knowledge.schema.query_schema import QueryRequest, StreamSubmitResponse, QueryResponse
from knowledge.services.query_service import QueryService
from knowledge.utils.sse_util import create_sse_queue, sse_generator


def create_app() -> FastAPI:
    """创建FastAPI应用"""
    app = FastAPI(title="查询服务器", description="知识库查询服务")

    # 解决跨域问题
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # 允许所有来源
        allow_credentials=True,  # 允许携带请求头
        allow_methods=["*"],  # 允许所有方法
        allow_headers=["*"],  # 允许所有头部
    )

    # 注册路由
    register_routers(app)

    front_page_dir = get_front_page_dir()
    if front_page_dir and os.path.exists(front_page_dir):
        app.mount("/front", StaticFiles(directory=front_page_dir))


    return app


def register_routers(app: FastAPI):
    @app.get("/chat.html")
    async def chat_page():
        return FileResponse(os.path.join(get_front_page_dir(), "chat.html"))

    @app.get("/manual-images/{bucket}/{document}/{filename}", response_class=Response)
    def manual_image(bucket: str, document: str, filename: str):
        # 只读当前桶中由 MinerU 导入的插图，不接受任意 URL 或原始上传文件。
        if (bucket != os.getenv("MINIO_BUCKET_NAME")
                or document in {".", "..", "origin_file"}
                or re.search(r"[\\\x00-\x1f]", document)
                or not re.fullmatch(r"[0-9a-f]{64}\.(?:jpe?g|png|webp|gif|bmp)", filename, re.I)):
            raise HTTPException(404, "找不到手册插图")
        try:
            client = StorageClients.get_minio_client()
            obj = client.get_object(bucket, f"{document}/{filename}")
            try:
                limit = 16 * 1024 * 1024
                data = obj.read(limit + 1)
                if len(data) > limit:
                    raise HTTPException(413, "手册插图过大")
            finally:
                obj.close()
                obj.release_conn()
        except S3Error as exc:
            if exc.code in {"NoSuchKey", "NoSuchObject", "NoSuchBucket"}:
                raise HTTPException(404, "找不到手册插图") from exc
            raise HTTPException(502, "读取手册插图失败") from exc
        except (OSError, HTTPError, MinioException) as exc:
            raise HTTPException(502, "图片服务暂时不可用") from exc
        return Response(data, media_type=mimetypes.guess_type(filename)[0], headers={
            "Cache-Control": "private, max-age=86400",
            "X-Content-Type-Options": "nosniff",
        })

    @app.post("/query")
    async def query(request: QueryRequest,
                    background_task: BackgroundTasks,
                    service: QueryService = Depends(get_query_service)):
        # 1.获取session_id
        session_id = request.session_id or service.generate_session_id()

        # 2.获取任务Id
        task_id = service.generate_task_id()

        # 3.开启流式
        if request.is_stream:
            # 3.1 必须在返回响应前创建队列，否则前端请求/stream 时 队列不存在
            create_sse_queue(task_id)

            # 3.2 后台运行Graph
            background_task.add_task(service.run_query_graph, session_id, task_id,request.query, True)

            # 3.3 返回响应
            return StreamSubmitResponse(message="查询流程已启动，请稍候...", task_id=task_id, session_id=session_id)

        # 4.非流式
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, service.run_query_graph, session_id, task_id, request.query, False)

        # 5.获取答案
        answer = service.get_answer(task_id)

        # 6.返回答案
        return QueryResponse(message="处理完成", session_id=session_id, answer=answer,task_id=task_id)

    @app.get("/history/{session_id}")
    async def get_history(session_id: str, limit: int = 50, service: QueryService = Depends(get_query_service)):
        try:
            history_items = service.get_history(session_id, limit)
            return {"session_id": session_id, "items": history_items}
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"获取历史记录异常：str(e)")

    # TODO: 若新版前端保留“清空对话”，将此路由改为 DELETE /history/{session_id}，修复与读取路由重复注册的问题。
    @app.get("/history/{session_id}")
    async def clear_chat_history(session_id: str, service: QueryService = Depends(get_query_service)):
        count = service.clear_history(session_id)
        return {"message": "历史记录清除成功", "deleted_count": count}

    # TODO: 增加 GET /status/{task_id}，供前端断线后查询任务状态、最终答案或失败原因。
    @app.get("/stream/{task_id}")
    async def stream(task_id: str, request: Request):
        """SSE实时返回结果"""
        return StreamingResponse(
            sse_generator(task_id, request), media_type="text/event-stream"
        )


if __name__ == "__main__":
    uvicorn.run(app=create_app(), host="localhost", port=8001, log_level="info")
