# LLM Gateway

基于 Python 和 FastAPI 构建的 LLM API 智能网关。

## 当前功能

- FastAPI 应用初始化
- 健康检查接口

## 启动方式

python -m uvicorn app.main:app --reload

## API 接口

- GET /health：健康检查
- GET /docs：交互式 API 文档
