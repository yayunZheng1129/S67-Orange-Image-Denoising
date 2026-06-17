"""
自适应中值滤波核心算法模块

算法原理（基于冈萨雷斯《数字图像处理》）：
  自适应中值滤波器分为两个处理层次：

  层次A：
    A1 = Zmed - Zmin
    A2 = Zmed - Zmax
    如果 A1 > 0 且 A2 < 0，转到层次B
    否则，增大窗口尺寸
    如果窗口尺寸 <= Smax，重复层次A
    否则，输出 Zmed

  层次B：
    B1 = Zxy - Zmin
    B2 = Zxy - Zmax
    如果 B1 > 0 且 B2 < 0，输出 Zxy（原像素值）
    否则，输出 Zmed（中值）

  其中：
    Zxy  = 当前像素灰度值
    Zmin = 窗口内最小灰度值
    Zmax = 窗口内最大灰度值
    Zmed = 窗口内中值灰度值
    Smax = 允许的最大窗口尺寸
"""

import numpy as np


def adaptive_median_filter(image, max_window_size=7):
    """
    自适应中值滤波

    参数:
        image: 输入灰度图像 (numpy array, uint8)
        max_window_size: 允许的最大滤波窗口尺寸（必须为奇数）

    返回:
        filtered_image: 滤波后的图像
    """
    # 确保最大窗口为奇数
    if max_window_size % 2 == 0:
        max_window_size += 1

    rows, cols = image.shape
    filtered_image = image.copy()

    # 对图像进行边界填充（使用最大窗口的一半作为填充宽度）
    pad_size = max_window_size // 2
    padded_image = np.pad(image, pad_size, mode='edge')

    # 逐像素处理
    for i in range(rows):
        for j in range(cols):
            # 在填充后的图像中，当前像素的实际位置
            pi = i + pad_size
            pj = j + pad_size

            # 调用层次A处理
            filtered_image[i, j] = _process_level_A(
                padded_image, pi, pj, max_window_size
            )

    return filtered_image


def _process_level_A(padded_image, center_i, center_j, max_window_size):
    """
    层次A处理：判断中值是否为脉冲噪声

    如果中值不是噪声（Zmin < Zmed < Zmax），则转到层次B进一步判断
    如果中值是噪声，则增大窗口继续判断，直到窗口达到最大
    """
    # 从最小窗口（3×3）开始，这里可以改成5×5等？
    window_size = 3

    while window_size <= max_window_size:
        half = window_size // 2

        # 提取当前窗口区域
        window = padded_image[
            center_i - half: center_i + half + 1,
            center_j - half: center_j + half + 1
        ]

        # 计算窗口内的统计量，注释这些是因为虽然能跑，但会溢出，修改后转为int避免uint8溢出
#        z_min = np.min(window)
#        z_max = np.max(window)
#        z_med = np.median(window)

        # 当前像素值
#        z_xy = padded_image[center_i, center_j]
        z_min = int(np.min(window))
        z_max = int(np.max(window))
        z_med = int(np.median(window))
        z_xy = int(padded_image[center_i, center_j])

        # 层次A判断
        a1 = z_med - z_min
        a2 = z_med - z_max

        if a1 > 0 and a2 < 0:
            # 中值不是脉冲噪声，转到层次B
            return _process_level_B(z_xy, z_min, z_max, z_med)
        else:
            # 中值可能是噪声，增大窗口
            window_size += 2

    # 窗口已达到最大，输出中值
    return int(z_med)


def _process_level_B(z_xy, z_min, z_max, z_med):
    """
    层次B处理：判断当前像素本身是否为噪声

    如果当前像素不是噪声（Zmin < Zxy < Zmax），保留原值
    如果当前像素是噪声，用中值替换

    参数已由层次A转为int，此处不会再溢出
    """
    b1 = z_xy - z_min
    b2 = z_xy - z_max

    if b1 > 0 and b2 < 0:
        # 当前像素不是噪声，保留原值
        return int(z_xy)
    else:
        # 当前像素是噪声，用中值替换
        return int(z_med)