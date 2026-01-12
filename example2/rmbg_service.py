# rmbg_service.py
import io
import os
import time
import logging
import numpy as np
from typing import Optional
from PIL import Image
import onnxruntime as ort
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 初始化 FastAPI 应用
app = FastAPI(title="RMBG Background Removal Service",
              description="基于 RMBG-1.4 模型的图片背景移除服务",
              version="1.0.0")

# 添加 CORS 中间件（允许跨域请求）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 生产环境应限制具体域名
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 模型配置
MODEL_PATH = "../RMBG-1.4.onnx"
MAX_FILE_SIZE = 20 * 1024 * 1024  # 20MB 最大文件大小
SUPPORTED_FORMATS = {"image/jpeg", "image/png", "image/jpg", "image/webp"}

# 验证模型文件
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"模型文件不存在，请下载并放置到 {MODEL_PATH}")

# 初始化 ONNX 运行时
try:
    # 配置 ONNX Runtime 选项
    providers = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if ort.get_device() == 'GPU' else [
        'CPUExecutionProvider']

    ort_session = ort.InferenceSession(
        MODEL_PATH,
        providers=providers,
        sess_options=ort.SessionOptions()
    )

    # 获取模型输入信息
    model_input = ort_session.get_inputs()[0]
    input_name = model_input.name
    input_shape = model_input.shape  # [1, 3, 1024, 1024]

    logger.info(f"模型加载成功，输入形状: {input_shape}")
    logger.info(f"可用执行提供者: {ort_session.get_providers()}")

except Exception as e:
    logger.error(f"模型加载失败: {e}")
    raise


def validate_image(file: UploadFile) -> None:
    """验证上传的图片文件"""
    # 检查文件大小
    if file.size and file.size > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail=f"文件过大，最大支持 {MAX_FILE_SIZE // 1024 // 1024}MB"
        )

    # 检查文件格式
    if file.content_type not in SUPPORTED_FORMATS:
        raise HTTPException(
            status_code=400,
            detail=f"不支持的图片格式。支持的格式: {', '.join(SUPPORTED_FORMATS)}"
        )


def preprocess_image(image: Image.Image) -> np.ndarray:
    """预处理图片，适配模型输入要求"""
    # 确保图片是 RGB 模式
    if image.mode != 'RGB':
        image = image.convert('RGB')

    # 保存原始尺寸
    original_size = image.size

    # 调整尺寸为 1024x1024，保持长宽比进行填充
    target_size = (1024, 1024)
    img_pil = image.resize(target_size, Image.Resampling.LANCZOS)

    # 转换为 numpy 数组并归一化
    img_array = np.array(img_pil).astype(np.float32) / 255.0

    # HWC -> CHW
    img_array = img_array.transpose(2, 0, 1)

    # 增加 batch 维度
    img_array = np.expand_dims(img_array, axis=0)

    return img_array, original_size


def postprocess_image(original_image: Image.Image,
                      mask: np.ndarray,
                      original_size: tuple) -> Image.Image:
    """后处理，生成透明背景的抠图结果"""
    # 处理 mask
    mask = mask.squeeze()  # 移除 batch 维度

    # 将 mask 转为 PIL Image 并调整到原始尺寸
    mask_pil = Image.fromarray((mask * 255).astype(np.uint8))
    mask_pil = mask_pil.resize(original_size, Image.Resampling.LANCZOS)

    # 如果原始图片不是 RGBA，转换为 RGBA
    if original_image.mode != 'RGBA':
        original_image = original_image.convert('RGBA')

    # 应用 mask 创建透明背景
    rgba_array = np.array(original_image)
    rgba_array[:, :, 3] = np.array(mask_pil)

    result_image = Image.fromarray(rgba_array, mode='RGBA')
    return result_image


@app.post("/remove_background")
async def remove_background(file: UploadFile = File(...)):
    """
    移除图片背景

    Args:
        file: 上传的图片文件 (支持 JPEG, PNG, WebP)

    Returns:
        透明背景的 PNG 图片
    """
    start_time = time.time()

    try:
        # 1. 验证文件
        validate_image(file)

        # 2. 读取图片
        logger.info(f"处理图片: {file.filename}, 大小: {file.size} bytes")
        image_data = await file.read()

        # 3. 打开图片
        image = Image.open(io.BytesIO(image_data))

        # 4. 预处理
        logger.info(f"图片预处理: {image.size} -> 1024x1024")
        input_tensor, original_size = preprocess_image(image)

        # 5. 模型推理
        logger.info("开始模型推理...")
        inference_start = time.time()

        ort_inputs = {input_name: input_tensor}
        ort_outs = ort_session.run(None, ort_inputs)
        mask = ort_outs[0]  # [1, 1, 1024, 1024]

        inference_time = time.time() - inference_start
        logger.info(f"模型推理完成，耗时: {inference_time:.2f}秒")

        # 6. 后处理
        result_image = postprocess_image(image, mask, original_size)

        # 7. 转换为字节流
        img_byte_arr = io.BytesIO()
        result_image.save(img_byte_arr, format='PNG', optimize=True)
        img_byte_arr.seek(0)

        total_time = time.time() - start_time
        logger.info(f"处理完成，总耗时: {total_time:.2f}秒")

        # 8. 返回结果
        return StreamingResponse(
            img_byte_arr,
            media_type="image/png",
            headers={
                "Content-Disposition": "attachment; filename=result.png",
                "X-Processing-Time": f"{total_time:.2f}s"
            }
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"处理失败: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"图片处理失败: {str(e)}")


@app.get("/health")
async def health_check():
    """健康检查端点"""
    return {
        "status": "healthy",
        "model_loaded": True,
        "model_name": "RMBG-1.4",
        "service": "background-removal"
    }


@app.get("/")
async def root():
    """根端点，返回服务信息"""
    return {
        "service": "RMBG Background Removal API",
        "version": "1.0.0",
        "endpoints": {
            "POST /remove_background": "移除图片背景",
            "GET /health": "健康检查"
        }
    }


if __name__ == "__main__":
    import uvicorn

    # 启动服务配置
    uvicorn_config = {
        "app": "rmbg_service:app",
        "host": "0.0.0.0",
        "port": 8000,
        "reload": False,  # 生产环境设置为 False
        "workers": 1,  # ONNX 模型不支持多进程，使用 1 个 worker
        "log_level": "info",
        "timeout_keep_alive": 30,
    }

    logger.info(f"启动 RMBG 背景移除服务，监听 {uvicorn_config['host']}:{uvicorn_config['port']}")
    uvicorn.run(**uvicorn_config)