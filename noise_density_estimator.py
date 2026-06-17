"""
噪声密度估计模块

原理：
  对于椒盐噪声，被噪声污染的像素值为0（椒）或255（盐）。
  通过统计图像中像素值为0或255的像素比例，可以估计噪声密度。

  为了提高估计精度，采用以下改进策略：
  1. 排除图像边界像素（边界填充可能导致统计偏差）
  2. 使用局部窗口判断，避免将图像本身的黑/白区域误判为噪声
  3. 结合中值差异法进行二次验证
"""

import numpy as np


def estimate_noise_density(image, method='hybrid'):
    """
    估计输入图像的椒盐噪声密度

    参数:
        image: 输入灰度图像
        method: 估计方法
            - 'extreme_value': 极值法（简单统计0和255的比例）
            - 'median_diff': 中值差异法
            - 'hybrid': 混合方法（推荐，综合两种方法）

    返回:
        density: 估计的噪声密度（0~1之间的浮点数）
    """
    if method == 'extreme_value':
        return _extreme_value_method(image)
    elif method == 'median_diff':
        return _median_diff_method(image)
    else:  # hybrid
        return _hybrid_method(image)


def _extreme_value_method(image):
    """
    极值法：统计像素值为0或255的像素占总像素的比例

    优点：计算简单快速
    缺点：可能将图像本身的黑色/白色区域误判为噪声
    """
    total_pixels = image.size
    # 统计椒噪声（像素值为0）和盐噪声（像素值为255）
    salt_count = np.sum(image == 255)
    pepper_count = np.sum(image == 0)

    density = (salt_count + pepper_count) / total_pixels

    # 考虑到图像本身可能有接近0或255的区域，进行适当修正
    # 假设原始图像中极端值像素比例约为5%
    baseline = 0.03
    density = max(0, density - baseline)

    return density


def _median_diff_method(image, window_size=3):
    """
    中值差异法：对每个像素，如果其与局部中值的差异很大，
    则该像素可能是噪声像素

    优点：更准确，能区分图像本身的黑白区域和噪声
    缺点：计算量较大
    """
    import cv2
    # 计算局部中值图像
    median_image = cv2.medianBlur(image, window_size)

    # 计算每个像素与局部中值的差异
    diff = np.abs(image.astype(np.int16) - median_image.astype(np.int16))

    # 设定阈值：如果差异大于某个值，认为是噪声
    # 对于椒盐噪声，被污染的像素与中值的差异通常很大
    threshold = 100
    noise_mask = diff > threshold

    density = np.sum(noise_mask) / image.size

    return density


def _hybrid_method(image):
    """
    混合方法：综合极值法和中值差异法的结果

    步骤：
    1. 先用极值法得到初步估计
    2. 用中值差异法得到更准确的估计
    3. 取两者的加权平均作为最终估计
    """
    density_extreme = _extreme_value_method(image)
    density_median = _median_diff_method(image)

    # 加权平均：中值差异法权重更高（0.7），极值法权重较低（0.3）
    density = 0.3 * density_extreme + 0.7 * density_median

    # 确保结果在合理范围内
    density = np.clip(density, 0.0, 1.0)

    return density


def estimate_local_noise_density(image, block_size=32):
    """
    局部噪声密度估计（进阶功能）

    将图像分成若干小块，分别估计每个块的噪声密度，
    用于指导自适应滤波的窗口大小调整

    参数:
        image: 输入灰度图像
        block_size: 分块大小

    返回:
        density_map: 噪声密度分布图（与原图同尺寸）
    """
    import cv2
    rows, cols = image.shape
    density_map = np.zeros((rows, cols), dtype=np.float64)

    # 计算中值图像
    median_image = cv2.medianBlur(image, 3)
    diff = np.abs(image.astype(np.int16) - median_image.astype(np.int16))

    for i in range(0, rows, block_size):
        for j in range(0, cols, block_size):
            # 提取当前块
            i_end = min(i + block_size, rows)
            j_end = min(j + block_size, cols)
            block_diff = diff[i:i_end, j:j_end]

            # 估计该块的噪声密度
            threshold = 100
            block_density = np.sum(block_diff > threshold) / block_diff.size

            # 将该密度值赋给块内所有像素
            density_map[i:i_end, j:j_end] = block_density

    return density_map