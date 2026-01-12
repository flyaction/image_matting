# image_matting
使用本地RMBG-1.4模型实现抠图功能

## 下载模型 （大概176M）
https://huggingface.co/briaai/RMBG-1.4/tree/main/onnx  

## 安装依赖
pip install fastapi uvicorn pillow numpy onnxruntime pydantic aiohttp python-multipart

## 启动服务
python rmbg_server.py
或
uvicorn rmbg_service:app --host 0.0.0.0 --port 8000 --reload

## 接口文档
http://localhost:8000/docs //传入图片url


