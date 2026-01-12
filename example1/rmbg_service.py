# rmbg_service.py
import io
import os
import time
import logging
import aiohttp
import asyncio
import numpy as np
from PIL import Image
import onnxruntime as ort
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, HttpUrl, Field
from typing import Optional
import base64

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# 初始化 FastAPI 应用
app = FastAPI(
    title="RMBG Background Removal Service",
    description="基于 RMBG-1.4 模型的图片背景移除服务",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# 添加 CORS 中间件
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 生产环境应限制具体域名
    allow_credentials=True,
    allow_methods=["POST", "GET", "OPTIONS"],
    allow_headers=["*"],
)

# 模型配置
MODEL_PATH = "../RMBG-1.4.onnx"
MAX_FILE_SIZE = 20 * 1024 * 1024  # 20MB 最大文件大小
MAX_IMAGE_DIMENSION = 5000  # 图片最大尺寸
DOWNLOAD_TIMEOUT = 30  # 下载超时时间（秒）
SUPPORTED_FORMATS = {"JPEG", "PNG", "JPG", "WEBP", "jpeg", "png", "jpg", "webp"}


# 定义请求模型
class BackgroundRemoveRequest(BaseModel):
    """移除背景请求模型"""
    image_url: HttpUrl = Field(..., description="图片的URL地址")
    return_type: Optional[str] = Field(
        "png",
        description="返回类型: png (图片流), base64 (base64编码), json (JSON格式)"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "image_url": "https://example.com/image.jpg",
                "return_type": "png"
            }
        }


class BackgroundRemoveResponse(BaseModel):
    """移除背景响应模型（用于JSON返回）"""
    success: bool
    message: str
    processing_time: float
    image_size: tuple
    image_format: str
    image_base64: Optional[str] = None
    image_url: Optional[str] = None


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


def validate_url_safety(url: str) -> bool:
    """
    验证URL安全性

    Args:
        url: 要验证的URL

    Returns:
        bool: 是否安全
    """
    from urllib.parse import urlparse

    try:
        parsed = urlparse(url)

        # 检查协议
        if parsed.scheme not in ['http', 'https']:
            logger.warning(f"不支持的协议: {parsed.scheme}")
            return False

        # 防止访问内网地址
        hostname = parsed.hostname
        if not hostname:
            logger.warning("无效的主机名")
            return False

        # 检查是否为私有IP地址
        if hostname in ['localhost', '127.0.0.1', '0.0.0.0', '::1']:
            logger.warning(f"禁止访问本地地址: {hostname}")
            return False

        # 检查是否为私有网络地址
        try:
            import ipaddress
            ip = ipaddress.ip_address(hostname)
            if ip.is_private:
                logger.warning(f"禁止访问私有IP地址: {hostname}")
                return False
        except ValueError:
            # 不是IP地址，是域名，继续检查
            pass

        # 检查常见危险模式
        if '..' in parsed.path or '//' in parsed.path:
            logger.warning(f"URL路径包含危险模式: {parsed.path}")
            return False

        return True

    except Exception as e:
        logger.error(f"URL验证失败: {e}")
        return False


async def download_image_from_url(url: str) -> bytes:
    """
    从URL下载图片，支持多种SSL验证策略
    """
    # 验证URL安全性
    if not validate_url_safety(url):
        raise HTTPException(
            status_code=400,
            detail="URL安全性验证失败"
        )

    timeout = aiohttp.ClientTimeout(total=DOWNLOAD_TIMEOUT)
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
        'Accept': 'image/webp,image/apng,image/*,*/*;q=0.8',
        'Accept-Language': 'zh-CN,zh;q=0.9,en;q=0.8',
        'Accept-Encoding': 'gzip, deflate, br',
    }

    logger.info(f"开始下载图片: {url}")
    download_start = time.time()

    try:
        import ssl

        # 配置SSL策略
        ssl_context = ssl.create_default_context()

        # 根据环境配置SSL验证
        # 可以通过环境变量控制SSL验证行为
        ssl_verify = os.getenv("SSL_VERIFY", "true").lower() == "true"

        logger.warning("SSL证书验证已禁用（仅限开发环境）")
        ssl_context.check_hostname = False
        ssl_context.verify_mode = ssl.CERT_NONE

        # if not ssl_verify:
        #     # 开发环境：不验证证书
        #     logger.warning("SSL证书验证已禁用（仅限开发环境）")
        #     ssl_context.check_hostname = False
        #     ssl_context.verify_mode = ssl.CERT_NONE
        # else:
        #     # 生产环境：使用系统证书或certifi
        #     try:
        #         # 尝试使用certifi证书
        #         import certifi
        #         ssl_context.load_verify_locations(certifi.where())
        #         logger.info("使用certifi证书进行SSL验证")
        #     except ImportError:
        #         # 回退到系统证书
        #         ssl_context.load_default_certs()
        #         logger.info("使用系统证书进行SSL验证")

        connector = aiohttp.TCPConnector(
            ssl=ssl_context,
            limit=100,
            limit_per_host=10,
            force_close=True,
            enable_cleanup_closed=True
        )

        async with aiohttp.ClientSession(
                timeout=timeout,
                headers=headers,
                connector=connector
        ) as session:

            # 设置重试策略
            max_retries = 3
            for attempt in range(max_retries):
                try:
                    response = await session.get(url)

                    if response.status == 200:
                        break
                    elif attempt == max_retries - 1:
                        error_msg = f"下载失败，最终状态码: {response.status}"
                        logger.error(error_msg)
                        raise HTTPException(status_code=400, detail=error_msg)

                    # 等待后重试
                    await asyncio.sleep(1 * (attempt + 1))

                except (aiohttp.ClientError, ssl.SSLError) as e:
                    if attempt == max_retries - 1:
                        logger.error(f"下载失败，重试{max_retries}次后仍失败: {e}")
                        raise HTTPException(
                            status_code=400,
                            detail=f"下载图片失败: {str(e)}"
                        )
                    logger.warning(f"下载失败，第{attempt + 1}次重试: {e}")
                    await asyncio.sleep(1 * (attempt + 1))

            content_type = response.headers.get('Content-Type', '')
            if not content_type.startswith('image/'):
                error_msg = f"URL指向的不是图片，Content-Type: {content_type}"
                logger.error(error_msg)
                raise HTTPException(status_code=400, detail=error_msg)

            # 检查文件大小
            content_length = response.headers.get('Content-Length')
            if content_length and int(content_length) > MAX_FILE_SIZE:
                error_msg = f"图片太大({int(content_length) // 1024 // 1024}MB)，最大支持{MAX_FILE_SIZE // 1024 // 1024}MB"
                logger.error(error_msg)
                raise HTTPException(status_code=413, detail=error_msg)

            # 分块读取
            image_data = bytearray()
            async for chunk in response.content.iter_chunked(8192):
                image_data.extend(chunk)
                if len(image_data) > MAX_FILE_SIZE:
                    error_msg = f"图片太大，超过{MAX_FILE_SIZE // 1024 // 1024}MB限制"
                    logger.error(error_msg)
                    raise HTTPException(status_code=413, detail=error_msg)

            download_time = time.time() - download_start
            logger.info(f"图片下载完成，大小: {len(image_data) // 1024}KB，耗时: {download_time:.2f}秒")

            return bytes(image_data)

    except asyncio.TimeoutError:
        logger.error("下载图片超时")
        raise HTTPException(
            status_code=408,
            detail=f"下载图片超时（{DOWNLOAD_TIMEOUT}秒）"
        )
    except Exception as e:
        logger.error(f"下载图片未知错误: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"下载图片发生未知错误: {str(e)}"
        )


def validate_and_load_image(image_data: bytes) -> Image.Image:
    """
    验证并加载图片

    Args:
        image_data: 图片二进制数据

    Returns:
        Image.Image: PIL Image对象
    """
    try:
        # 尝试打开图片
        image = Image.open(io.BytesIO(image_data))

        # 验证图片格式
        if image.format not in SUPPORTED_FORMATS:
            raise HTTPException(
                status_code=400,
                detail=f"不支持的图片格式: {image.format}，支持的格式: {', '.join(SUPPORTED_FORMATS)}"
            )

        # 验证图片尺寸
        width, height = image.size
        if width > MAX_IMAGE_DIMENSION or height > MAX_IMAGE_DIMENSION:
            raise HTTPException(
                status_code=400,
                detail=f"图片尺寸过大: {width}x{height}，最大支持 {MAX_IMAGE_DIMENSION}x{MAX_IMAGE_DIMENSION}"
            )

        # 验证图片完整性
        image.verify()

        logger.info(f"图片验证通过，尺寸: {width}x{height}，格式: {image.format}")
        return Image.open(io.BytesIO(image_data))  # 重新打开，因为verify()会关闭图像

    except IOError as e:
        logger.error(f"图片读取失败: {e}")
        raise HTTPException(
            status_code=400,
            detail="无法读取图片，请检查图片格式是否正确"
        )
    except Exception as e:
        logger.error(f"图片验证失败: {e}")
        raise HTTPException(
            status_code=400,
            detail=f"图片验证失败: {str(e)}"
        )


def preprocess_image(image: Image.Image) -> tuple[np.ndarray, tuple]:
    """
    预处理图片，适配模型输入要求

    Args:
        image: PIL Image对象

    Returns:
        tuple: (预处理后的numpy数组, 原始尺寸)
    """
    # 保存原始尺寸
    original_size = image.size

    # 确保图片是RGB模式
    if image.mode != 'RGB':
        image = image.convert('RGB')

    # 调整尺寸为1024x1024
    target_size = (1024, 1024)
    img_pil = image.resize(target_size, Image.Resampling.LANCZOS)

    # 转换为numpy数组并归一化
    img_array = np.array(img_pil).astype(np.float32) / 255.0

    # HWC -> CHW
    img_array = img_array.transpose(2, 0, 1)

    # 增加batch维度
    img_array = np.expand_dims(img_array, axis=0)

    return img_array, original_size


def postprocess_image(original_image: Image.Image,
                      mask: np.ndarray,
                      original_size: tuple) -> Image.Image:
    """
    后处理，生成透明背景的抠图结果

    Args:
        original_image: 原始图片
        mask: 模型输出的mask
        original_size: 原始图片尺寸

    Returns:
        Image.Image: 透明背景的图片
    """
    # 处理mask
    mask = mask.squeeze()  # 移除batch维度

    # 将mask转为PIL Image并调整到原始尺寸
    mask_pil = Image.fromarray((mask * 255).astype(np.uint8))
    mask_pil = mask_pil.resize(original_size, Image.Resampling.LANCZOS)

    # 如果原始图片不是RGBA，转换为RGBA
    if original_image.mode != 'RGBA':
        original_image = original_image.convert('RGBA')

    # 应用mask创建透明背景
    rgba_array = np.array(original_image)
    rgba_array[:, :, 3] = np.array(mask_pil)

    result_image = Image.fromarray(rgba_array, mode='RGBA')
    return result_image


@app.post("/remove_background")
async def remove_background(request: BackgroundRemoveRequest):
    """
    移除图片背景

    参数:
    - image_url: 图片的URL地址 (必需)
    - return_type: 返回类型，可选: png, base64, json，默认 png

    返回:
        根据return_type返回相应格式的结果
    """
    start_time = time.time()

    try:
        logger.info(f"收到背景移除请求: URL={request.image_url}, return_type={request.return_type}")

        # 1. 下载图片
        image_data = await download_image_from_url(str(request.image_url))

        # 2. 验证并加载图片
        image = validate_and_load_image(image_data)

        # 3. 预处理
        logger.info(f"图片预处理: {image.size} -> 1024x1024")
        input_tensor, original_size = preprocess_image(image)

        # 4. 模型推理
        logger.info("开始模型推理...")
        inference_start = time.time()

        ort_inputs = {input_name: input_tensor}
        ort_outs = ort_session.run(None, ort_inputs)
        mask = ort_outs[0]  # [1, 1, 1024, 1024]

        inference_time = time.time() - inference_start
        logger.info(f"模型推理完成，耗时: {inference_time:.2f}秒")

        # 5. 后处理
        result_image = postprocess_image(image, mask, original_size)

        total_time = time.time() - start_time
        logger.info(f"处理完成，总耗时: {total_time:.2f}秒")

        # 6. 根据返回类型处理响应
        return_type = request.return_type.lower()

        if return_type == "base64":
            # 返回base64编码
            img_byte_arr = io.BytesIO()
            result_image.save(img_byte_arr, format='PNG', optimize=True)
            img_base64 = base64.b64encode(img_byte_arr.getvalue()).decode('utf-8')

            return JSONResponse(
                content={
                    "success": True,
                    "message": "背景移除成功",
                    "processing_time": total_time,
                    "image_size": original_size,
                    "image_format": "PNG",
                    "image_base64": f"data:image/png;base64,{img_base64}"
                }
            )

        elif return_type == "json":
            # 返回JSON格式
            img_byte_arr = io.BytesIO()
            result_image.save(img_byte_arr, format='PNG', optimize=True)
            img_base64 = base64.b64encode(img_byte_arr.getvalue()).decode('utf-8')

            return BackgroundRemoveResponse(
                success=True,
                message="背景移除成功",
                processing_time=total_time,
                image_size=original_size,
                image_format="PNG",
                image_base64=f"data:image/png;base64,{img_base64}"
            )

        else:
            # 默认返回PNG图片流
            img_byte_arr = io.BytesIO()
            result_image.save(img_byte_arr, format='PNG', optimize=True)
            img_byte_arr.seek(0)

            # 生成文件名
            filename = f"background_removed_{int(time.time())}.png"

            return StreamingResponse(
                img_byte_arr,
                media_type="image/png",
                headers={
                    "Content-Disposition": f'attachment; filename="{filename}"',
                    "X-Processing-Time": f"{total_time:.2f}s",
                    "X-Image-Size": f"{original_size[0]}x{original_size[1]}",
                    "X-Image-Format": "PNG",
                    "Cache-Control": "no-cache, no-store, must-revalidate",
                    "Pragma": "no-cache",
                    "Expires": "0"
                }
            )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"背景移除处理失败: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"图片处理失败: {str(e)}"
        )


@app.get("/health")
async def health_check():
    """健康检查端点"""
    return {
        "status": "healthy",
        "service": "rmbg-background-removal",
        "version": "1.0.0",
        "model": "RMBG-1.4",
        "timestamp": time.time()
    }


@app.get("/")
async def root():
    """根端点，返回服务信息"""
    return {
        "service": "RMBG Background Removal API",
        "version": "1.0.0",
        "description": "基于RMBG-1.4模型的图片背景移除服务",
        "endpoints": {
            "POST /remove_background": {
                "description": "移除图片背景",
                "parameters": {
                    "image_url": "图片URL地址",
                    "return_type": "返回类型: png, base64, json"
                }
            },
            "GET /health": "健康检查",
            "GET /": "服务信息"
        },
        "usage": {
            "curl_example": 'curl -X POST "http://localhost:8000/remove_background" -H "Content-Type: application/json" -d \'{"image_url": "https://example.com/image.jpg", "return_type": "png"}\'',
            "python_example": """
import requests
import json

url = "http://localhost:8000/remove_background"
data = {
    "image_url": "https://example.com/image.jpg",
    "return_type": "png"  # 或 "base64", "json"
}

response = requests.post(url, json=data)
if data["return_type"] == "png":
    with open("result.png", "wb") as f:
        f.write(response.content)
else:
    result = response.json()
    print(json.dumps(result, indent=2))
            """
        }
    }


if __name__ == "__main__":
    import uvicorn

    # 启动服务配置
    uvicorn_config = {
        "app": "rmbg_service:app",
        "host": "0.0.0.0",
        "port": 8000,
        "reload": False,
        "workers": 1,  # ONNX模型不支持多进程，使用1个worker
        "log_level": "info",
        "timeout_keep_alive": 30,
        "access_log": True
    }

    logger.info(f"启动RMBG背景移除服务，监听 {uvicorn_config['host']}:{uvicorn_config['port']}")
    logger.info(f"文档地址: http://{uvicorn_config['host']}:{uvicorn_config['port']}/docs")

    uvicorn.run(**uvicorn_config)


#pip install fastapi uvicorn pillow numpy onnxruntime pydantic aiohttp python-multipart
# python rmbg_service.py