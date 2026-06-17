"""
工具函数模块
包含：椒盐噪声添加、标准中值滤波、PSNR计算
"""

import numpy as np
import cv2


def add_salt_pepper_noise(image, density=0.3):
    """
    向图像添加椒盐噪声

    参数:
        image: 输入灰度图像 (numpy array)
        density: 噪声密度，取值范围 [0, 1]，表示被噪声污染的像素比例

    返回:
        noisy_image: 加噪后的图像
    """
    noisy_image = image.copy()
    rows, cols = image.shape
    total_pixels = rows * cols

    # 计算需要添加噪声的像素数量
    num_noise_pixels = int(total_pixels * density)

    # 随机选择像素位置
    # 一半为盐噪声（白色，255），一半为椒噪声（黑色，0）
    coords_y = np.random.randint(0, rows, num_noise_pixels)
    coords_x = np.random.randint(0, cols, num_noise_pixels)

    # 前半部分设为盐噪声（白点），后半部分设为椒噪声（黑点）
    half = num_noise_pixels // 2
    noisy_image[coords_y[:half], coords_x[:half]] = 255   # 盐噪声
    noisy_image[coords_y[half:], coords_x[half:]] = 0     # 椒噪声

    return noisy_image


def standard_median_filter(image, kernel_size=3):
    """
    标准中值滤波（固定窗口大小）

    参数:
        image: 输入灰度图像
        kernel_size: 滤波窗口大小（必须为奇数），默认3×3

    返回:
        filtered_image: 滤波后的图像
    """
    # 使用OpenCV内置的中值滤波函数
    # cv2.medianBlur 要求 kernel_size 为奇数且大于1
    filtered_image = cv2.medianBlur(image, kernel_size)
    return filtered_image


def calculate_psnr(original, processed):
    """
    计算峰值信噪比（PSNR）

    PSNR = 10 * log10(MAX^2 / MSE)
    其中 MAX 为图像像素最大取值（灰度图为255），MSE为均方误差

    参数:
        original: 原始无噪声图像
        processed: 处理后的图像

    返回:
        psnr_value: PSNR值（单位：dB）
    """
    # 确保图像数据类型一致
    original = original.astype(np.float64)
    processed = processed.astype(np.float64)

    # 计算均方误差 MSE
    mse = np.mean((original - processed) ** 2)

    if mse == 0:
        return float('inf')  # 完全相同，PSNR为无穷大

    max_pixel_value = 255.0
    psnr_value = 10 * np.log10((max_pixel_value ** 2) / mse)

    return psnr_value