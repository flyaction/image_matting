<?php
// rmbg_demo.php
header("Content-Type: text/html; charset=utf-8");

// Python 服务地址
define('API_URL', 'http://127.0.0.1:8000/remove_background');

// 处理表单提交
if ($_SERVER['REQUEST_METHOD'] === 'POST' && isset($_FILES['image'])) {
    $imageFile = $_FILES['image'];

    // 验证文件
    if ($imageFile['error'] !== UPLOAD_ERR_OK) {
        die("文件上传失败，错误码：{$imageFile['error']}");
    }

    // 允许的文件类型
    $allowedTypes = ['image/jpeg', 'image/png', 'image/webp'];
    $fileType = mime_content_type($imageFile['tmp_name']);
    if (!in_array($fileType, $allowedTypes)) {
        die("仅支持 JPG/PNG/WEBP 格式的图片");
    }

    // 准备请求数据
    $curlFile = new CURLFile($imageFile['tmp_name'], $fileType, $imageFile['name']);
    $postData = [
        'file' => $curlFile
    ];

    // 初始化 curl
    $ch = curl_init();
    curl_setopt($ch, CURLOPT_URL, API_URL);
    curl_setopt($ch, CURLOPT_POST, true);
    curl_setopt($ch, CURLOPT_POSTFIELDS, $postData);
    curl_setopt($ch, CURLOPT_RETURNTRANSFER, true);
    curl_setopt($ch, CURLOPT_TIMEOUT, 30); // 设置超时时间

    $start = microtime(true);

    // 执行请求
    $response = curl_exec($ch);
    $httpCode = curl_getinfo($ch, CURLINFO_HTTP_CODE);
    $error = curl_error($ch);
    curl_close($ch);

    // 处理响应
    if ($error) {
        die("请求失败：{$error}");
    }

    $end = microtime(true);


    var_dump($end-$start);

    if ($httpCode === 200) {
        // 保存抠图结果到本地
        $outputPath = 'output_' . time() . '.png';
        file_put_contents($outputPath, $response);
        echo "<h3>抠图成功！</h3>";
        echo "<img src='{$outputPath}' style='max-width: 500px;' /><br>";
        echo "<a href='{$outputPath}' download='抠图结果.png'>下载结果</a>";
    } else {
        // 输出错误信息
        $errorData = json_decode($response, true);
        die("处理失败：" . ($errorData['error'] ?? '未知错误'));
    }
}
?>

<!DOCTYPE html>
<html>
<head>
    <title>PHP 抠图示例</title>
</head>
<body>
<h2>图片抠图工具</h2>
<form method="post" enctype="multipart/form-data">
    <input type="file" name="image" accept="image/jpeg,image/png,image/webp" required>
    <button type="submit">开始抠图</button>
</form>
</body>
</html>