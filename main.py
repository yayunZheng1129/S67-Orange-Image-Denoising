"""
=============================================================
任务编号：S67
任务名称：脐橙图像自适应中值滤波系统
功能说明：
  1. 图像读取与加噪（高密度椒盐噪声）
  2. 标准中值滤波（3×3固定窗口）
  3. 自适应中值滤波（动态窗口）
  4. 噪声密度估计
  5. 窗口大小自适应调整
  6. 两种滤波效果PSNR对比
=============================================================
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import time
# 【修复1】：正确导入 font_manager 模块和 FontProperties 类
from matplotlib import font_manager
from matplotlib.font_manager import FontProperties  

from adaptive_median_filter import adaptive_median_filter
from noise_density_estimator import estimate_noise_density
from utils import add_salt_pepper_noise, standard_median_filter, calculate_psnr

# ================== 新增：跨平台中文字体处理 ==================
def get_chinese_font():
    """尝试获取可用的中文字体"""
    try:
        # 【修复2】：使用正确导入的 font_manager 获取字体列表
        font_list = font_manager.fontManager.ttflist
        chinese_fonts = [
            f for f in font_list 
            if any(name in f.name.lower() for name in ['simhei', 'yahei', 'song', 'kai', 'heiti'])
        ]
        
        if chinese_fonts:
            # 优先使用黑体
            for font in chinese_fonts:
                if 'simhei' in font.name.lower() or 'heiti' in font.name.lower():
                    return FontProperties(fname=font.fname)
            
            # 次选宋体
            for font in chinese_fonts:
                if 'song' in font.name.lower():
                    return FontProperties(fname=font.fname)
            
            # 最后返回第一个可用字体
            return FontProperties(fname=chinese_fonts[0].fname)
        
        # 如果找不到系统字体，尝试使用常见路径
        font_paths = [
            'C:/Windows/Fonts/simhei.ttf',         # Windows
            'C:/Windows/Fonts/msyh.ttc',           # Windows 微软雅黑
            '/System/Library/Fonts/PingFang.ttc',   # macOS
            '/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf',  # Linux
            '/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc',  # Linux
        ]
        
        for path in font_paths:
            try:
                return FontProperties(fname=path)
            except:
                continue
        
        # 【修复3】：如果所有尝试都失败，返回默认字体对象（不传带连字符的 sans-serif）
        # 传入列表格式或直接返回空对象可避免 ParseException
        return FontProperties(family=['sans-serif']) 
    
    except Exception as e:
        print(f"字体加载错误: {e}")
        # 兜底方案：返回无参数的默认 FontProperties
        return FontProperties()

# 创建中文字体对象
chinese_font = get_chinese_font()

# 设置全局字体（备用方案）
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False
# ============================================================

def main():
    print("=" * 60)
    print("  脐橙图像自适应中值滤波系统 (任务S67)")
    print("=" * 60)

    # =====================================================
    # 功能1：图像读取与加噪
    # =====================================================
    print("\n[功能1] 图像读取与加噪...")
    # 读取脐橙图像（灰度模式）
    original_image = cv2.imread("orange.jpg", cv2.IMREAD_GRAYSCALE)

    if original_image is None:
        # 若没有脐橙图片，自动生成一张测试用的脐橙模拟图像
        print("  未找到orange.jpg，自动生成模拟脐橙图像...")
        original_image = generate_test_orange_image()

    print(f"  原始图像尺寸: {original_image.shape}")

    # 添加高密度椒盐噪声（噪声密度30%）
    noise_density = 0.30
    noisy_image = add_salt_pepper_noise(original_image, noise_density)
    print(f"  已添加密度为 {noise_density*100:.0f}% 的椒盐噪声")

    # =====================================================
    # 功能4：噪声密度估计
    # =====================================================
    print("\n[功能4] 噪声密度估计...")
    estimated_density = estimate_noise_density(noisy_image)
    print(f"  估计的噪声密度: {estimated_density*100:.2f}%")
    print(f"  实际噪声密度:   {noise_density*100:.2f}%")
    print(f"  估计误差:       {abs(estimated_density - noise_density)*100:.2f}%")

    # =====================================================
    # 功能2：标准中值滤波（3×3固定窗口）
    # =====================================================
    print("\n[功能2] 标准中值滤波（3×3固定窗口）...")
    start_time = time.time()
    standard_result = standard_median_filter(noisy_image, kernel_size=3)
    standard_time = time.time() - start_time
    print(f"  标准中值滤波完成，耗时: {standard_time:.4f}秒")

    # =====================================================
    # 功能3 & 5：自适应中值滤波（动态窗口 + 窗口自适应调整）
    # =====================================================
    print("\n[功能3&5] 自适应中值滤波（动态窗口）...")
    # 根据估计的噪声密度确定最大窗口大小
    if estimated_density < 0.1:
        max_window = 5
    elif estimated_density < 0.3:
        max_window = 7
    elif estimated_density < 0.5:
        max_window = 9
    else:
        max_window = 11
    print(f"  根据噪声密度估计，最大窗口大小设为: {max_window}×{max_window}")

    start_time = time.time()
    adaptive_result = adaptive_median_filter(noisy_image, max_window_size=max_window)
    adaptive_time = time.time() - start_time
    print(f"  自适应中值滤波完成，耗时: {adaptive_time:.4f}秒")

    # =====================================================
    # 功能6：两种滤波效果PSNR对比
    # =====================================================
    print("\n[功能6] PSNR对比分析...")
    psnr_noisy = calculate_psnr(original_image, noisy_image)
    psnr_standard = calculate_psnr(original_image, standard_result)
    psnr_adaptive = calculate_psnr(original_image, adaptive_result)

    print(f"  噪声图像 PSNR:           {psnr_noisy:.2f} dB")
    print(f"  标准中值滤波 PSNR:       {psnr_standard:.2f} dB")
    print(f"  自适应中值滤波 PSNR:     {psnr_adaptive:.2f} dB")
    print(f"  自适应比标准提升:        {psnr_adaptive - psnr_standard:.2f} dB")

    # =====================================================
    # 输出要求：保存所有结果图像和PSNR数据
    # =====================================================
    print("\n[输出] 保存结果图像...")
    cv2.imwrite("result_noisy.png", noisy_image)
    cv2.imwrite("result_standard_median.png", standard_result)
    cv2.imwrite("result_adaptive_median.png", adaptive_result)

    # 保存PSNR数据到文本文件
    with open("psnr_results.txt", "w", encoding="utf-8") as f:
        f.write("=" * 50 + "\n")
        f.write("  脐橙图像滤波 PSNR 对比结果\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"噪声密度（设定值）:   {noise_density*100:.0f}%\n")
        f.write(f"噪声密度（估计值）:   {estimated_density*100:.2f}%\n\n")
        f.write(f"噪声图像 PSNR:           {psnr_noisy:.2f} dB\n")
        f.write(f"标准中值滤波 PSNR:       {psnr_standard:.2f} dB\n")
        f.write(f"自适应中值滤波 PSNR:     {psnr_adaptive:.2f} dB\n")
        f.write(f"自适应比标准提升:        {psnr_adaptive - psnr_standard:.2f} dB\n")
    print("  PSNR数据已保存至 psnr_results.txt")

    # =====================================================
    # 可视化展示
    # =====================================================
    print("\n[可视化] 生成对比图...")

    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    fig.suptitle('脐橙图像自适应中值滤波系统 — 处理结果对比', fontsize=18, fontweight='bold')

    # 第一行
    axes[0, 0].imshow(original_image, cmap='gray')
    axes[0, 0].set_title('原始脐橙图像', fontsize=13)
    axes[0, 0].axis('off')

    axes[0, 1].imshow(noisy_image, cmap='gray')
    axes[0, 1].set_title(f'椒盐噪声图像 (密度={noise_density*100:.0f}%)\nPSNR={psnr_noisy:.2f}dB', fontsize=13)
    axes[0, 1].axis('off')

    axes[0, 2].imshow(standard_result, cmap='gray')
    axes[0, 2].set_title(f'标准中值滤波 (3×3)\nPSNR={psnr_standard:.2f}dB', fontsize=13)
    axes[0, 2].axis('off')

    # 第二行
    axes[1, 0].imshow(adaptive_result, cmap='gray')
    axes[1, 0].set_title(f'自适应中值滤波 (max={max_window}×{max_window})\nPSNR={psnr_adaptive:.2f}dB', fontsize=13)
    axes[1, 0].axis('off')

    # PSNR对比柱状图
    methods = ['噪声图像', '标准中值滤波\n(3×3)', '自适应中值滤波\n(动态窗口)']
    psnr_values = [psnr_noisy, psnr_standard, psnr_adaptive]
    colors = ['#e74c3c', '#f39c12', '#27ae60']
    bars = axes[1, 1].bar(methods, psnr_values, color=colors, edgecolor='black', linewidth=1.2)
    axes[1, 1].set_title('PSNR 对比柱状图', fontsize=13)
    axes[1, 1].set_ylabel('PSNR (dB)', fontsize=12)
    axes[1, 1].set_ylim(0, max(psnr_values) * 1.3)
    for bar, val in zip(bars, psnr_values):
        axes[1, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                        f'{val:.2f}dB', ha='center', va='bottom', fontsize=11, fontweight='bold')

    # ================== 修改点：使用中文字体对象 ==================
    # 噪声密度估计信息 - 使用中文字体
    info_text = (
        f"系统运行信息\n"
        f"━━━━━━━━━━━━━━━━━━━\n"
        f"图像尺寸: {original_image.shape[0]}×{original_image.shape[1]}\n"
        f"设定噪声密度: {noise_density*100:.0f}%\n"
        f"估计噪声密度: {estimated_density*100:.2f}%\n"
        f"估计误差: {abs(estimated_density-noise_density)*100:.2f}%\n"
        f"━━━━━━━━━━━━━━━━━━━\n"
        f"标准滤波窗口: 3×3 (固定)\n"
        f"自适应最大窗口: {max_window}×{max_window}\n"
        f"━━━━━━━━━━━━━━━━━━━\n"
        f"标准滤波耗时: {standard_time:.4f}s\n"
        f"自适应滤波耗时: {adaptive_time:.4f}s\n"
        f"━━━━━━━━━━━━━━━━━━━\n"
        f"PSNR提升: +{psnr_adaptive-psnr_standard:.2f}dB"
    )
    # 关键修改：使用chinese_font字体对象
    axes[1, 2].text(0.1, 0.5, info_text, fontsize=11, 
                    fontproperties=chinese_font,  # 重要：使用中文字体对象
                    verticalalignment='center', transform=axes[1, 2].transAxes,
                    bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    # 关键修改：标题也使用中文字体
    axes[1, 2].set_title('系统运行信息', fontsize=13, fontproperties=chinese_font)
    axes[1, 2].axis('off')
    # ============================================================

    plt.tight_layout()
    plt.savefig("result_comparison.png", dpi=150, bbox_inches='tight')
    print("  对比图已保存至 result_comparison.png")
    plt.show()

    print("\n" + "=" * 60)
    print("  全部功能执行完毕！")
    print("=" * 60)


def generate_test_orange_image(size=512):
    """
    自动生成一张模拟脐橙灰度图像（用于没有真实图片时）
    使用圆形渐变模拟脐橙的外观特征
    """
    img = np.zeros((size, size), dtype=np.uint8)
    center = (size // 2, size // 2)
    radius = size // 2 - 20

    # 创建圆形渐变模拟脐橙
    y, x = np.ogrid[:size, :size]
    dist = np.sqrt((x - center[0])**2 + (y - center[1])**2)

    # 脐橙主体（圆形渐变）
    mask = dist <= radius
    img[mask] = (180 - 80 * (dist[mask] / radius)).astype(np.uint8)

    # 添加表面纹理
    noise_texture = np.random.normal(0, 8, (size, size)).astype(np.int16)
    img = np.clip(img.astype(np.int16) + noise_texture, 0, 255).astype(np.uint8)

    # 添加脐橙的特征"脐"（中心小凹陷）
    navel_radius = 20
    navel_mask = dist <= navel_radius
    img[navel_mask] = np.clip(img[navel_mask].astype(np.int16) - 40, 0, 255).astype(np.uint8)

    # 背景设为深色
    img[~mask] = 30

    return img


if __name__ == "__main__":
    main()