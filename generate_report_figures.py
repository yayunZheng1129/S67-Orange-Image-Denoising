"""
生成课程设计报告所需的额外图表
包括：流程图、系统架构图等
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np


def generate_system_architecture():
    """生成系统整体架构图"""
    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

    fig, ax = plt.subplots(figsize=(14, 8))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 8)
    ax.axis('off')
    ax.set_title('脐橙图像自适应中值滤波系统 — 整体架构图', fontsize=16, fontweight='bold')

    # 绘制模块框
    boxes = [
        (1, 6.5, 3, 0.8, '图像读取模块', '#3498db'),
        (5.5, 6.5, 3, 0.8, '椒盐噪声添加模块', '#e74c3c'),
        (10, 6.5, 3, 0.8, '噪声密度估计模块', '#9b59b6'),
        (1, 4.5, 3, 0.8, '标准中值滤波模块\n(3×3固定窗口)', '#f39c12'),
        (5.5, 4.5, 3.5, 0.8, '自适应中值滤波模块\n(动态窗口)', '#27ae60'),
        (10, 4.5, 3, 0.8, '窗口自适应调整模块', '#1abc9c'),
        (3.5, 2.2, 7, 0.8, 'PSNR对比分析模块', '#e67e22'),
        (3.5, 0.5, 7, 0.8, '结果可视化与输出模块', '#2c3e50'),
    ]

    for (x, y, w, h, text, color) in boxes:
        rect = mpatches.FancyBboxPatch((x, y), w, h,
                                        boxstyle="round,pad=0.1",
                                        facecolor=color, edgecolor='black',
                                        linewidth=1.5, alpha=0.85)
        ax.add_patch(rect)
        ax.text(x + w/2, y + h/2, text, ha='center', va='center',
                fontsize=10, fontweight='bold', color='white')

    # 绘制箭头连接
    arrow_style = dict(arrowstyle='->', color='#333333', lw=2)
    ax.annotate('', xy=(2.5, 6.5), xytext=(2.5, 7.5), arrowprops=arrow_style)
    ax.annotate('', xy=(7, 6.5), xytext=(4, 6.9), arrowprops=arrow_style)
    ax.annotate('', xy=(11.5, 6.5), xytext=(8.5, 6.9), arrowprops=arrow_style)
    ax.annotate('', xy=(2.5, 5.3), xytext=(2.5, 6.5), arrowprops=arrow_style)
    ax.annotate('', xy=(7.25, 5.3), xytext=(7, 6.5), arrowprops=arrow_style)
    ax.annotate('', xy=(11.5, 5.3), xytext=(11.5, 6.5), arrowprops=arrow_style)
    ax.annotate('', xy=(10, 4.9), xytext=(9, 4.9), arrowprops=arrow_style)
    ax.annotate('', xy=(7, 3.0), xytext=(2.5, 4.5), arrowprops=arrow_style)
    ax.annotate('', xy=(7, 3.0), xytext=(7.25, 4.5), arrowprops=arrow_style)
    ax.annotate('', xy=(7, 1.3), xytext=(7, 2.2), arrowprops=arrow_style)

    # 顶部输入标注
    ax.text(2.5, 7.7, '脐橙图像输入', ha='center', va='bottom',
            fontsize=11, fontweight='bold', color='#2c3e50')

    plt.tight_layout()
    plt.savefig("figure_system_architecture.png", dpi=150, bbox_inches='tight')
    plt.show()


def generate_adaptive_filter_flowchart():
    """生成自适应中值滤波算法流程图"""
    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

    fig, ax = plt.subplots(figsize=(10, 16))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 16)
    ax.axis('off')
    ax.set_title('自适应中值滤波算法流程图', fontsize=16, fontweight='bold')

    # 定义节点
    nodes = [
        # (x, y, w, h, text, shape, color)
        (3.5, 14.5, 3, 0.7, '开始', 'round', '#3498db'),
        (3, 13.2, 4, 0.7, '初始化窗口S=3×3', 'rect', '#ecf0f1'),
        (2.5, 11.9, 5, 0.7, '提取当前窗口像素\n计算Zmin, Zmax, Zmed', 'rect', '#ecf0f1'),
        (2, 10.4, 6, 0.7, '层次A: Zmed>Zmin\n且 Zmed<Zmax ?', 'diamond', '#f39c12'),
        (3, 9.0, 4, 0.7, '增大窗口 S=S+2', 'rect', '#ecf0f1'),
        (1.5, 7.6, 7, 0.7, 'S <= Smax ?', 'diamond', '#f39c12'),
        (2, 6.1, 6, 0.7, '层次B: Zxy>Zmin\n且 Zxy<Zmax ?', 'diamond', '#f39c12'),
        (0.5, 4.5, 3.5, 0.7, '输出 Zxy\n(保留原像素值)', 'rect', '#27ae60'),
        (6, 4.5, 3.5, 0.7, '输出 Zmed\n(用中值替换)', 'rect', '#e74c3c'),
        (3.5, 3.0, 3, 0.7, '处理下一像素', 'rect', '#ecf0f1'),
        (3.5, 1.5, 3, 0.7, '结束', 'round', '#3498db'),
    ]

    for (x, y, w, h, text, shape, color) in nodes:
        if shape == 'round':
            rect = mpatches.FancyBboxPatch((x, y), w, h,
                                            boxstyle="round,pad=0.2",
                                            facecolor=color, edgecolor='black',
                                            linewidth=1.5, alpha=0.9)
        elif shape == 'diamond':
            # 用矩形近似菱形判断框
            rect = mpatches.FancyBboxPatch((x, y), w, h,
                                            boxstyle="round,pad=0.15",
                                            facecolor=color, edgecolor='black',
                                            linewidth=1.5, alpha=0.85)
        else:
            rect = mpatches.FancyBboxPatch((x, y), w, h,
                                            boxstyle="square,pad=0.05",
                                            facecolor=color, edgecolor='black',
                                            linewidth=1.5, alpha=0.9)
        ax.add_patch(rect)
        ax.text(x + w/2, y + h/2, text, ha='center', va='center',
                fontsize=9, fontweight='bold')

    # 绘制箭头
    arrow_kw = dict(arrowstyle='->', color='#333', lw=1.8)
    connections = [
        (5, 14.5, 5, 13.9),   # 开始 -> 初始化
        (5, 13.2, 5, 12.6),   # 初始化 -> 提取窗口
        (5, 11.9, 5, 11.1),   # 提取窗口 -> 层次A判断
    ]
    for (x1, y1, x2, y2) in connections:
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1), arrowprops=arrow_kw)

    # 层次A -> 层次B (是)
    ax.annotate('', xy=(5, 6.8), xytext=(5, 10.4), arrowprops=arrow_kw)
    ax.text(5.15, 8.5, '是', fontsize=10, color='green', fontweight='bold')

    # 层次A -> 增大窗口 (否)
    ax.annotate('', xy=(5, 9.7), xytext=(8, 10.75), arrowprops=arrow_kw)
    ax.text(7.5, 10.8, '否', fontsize=10, color='red', fontweight='bold')

    # 增大窗口 -> S<=Smax
    ax.annotate('', xy=(5, 8.3), xytext=(5, 9.0), arrowprops=arrow_kw)

    # S<=Smax -> 提取窗口 (是，循环)
    ax.annotate('', xy=(2, 12.25), xytext=(1.5, 7.95),
                arrowprops=dict(arrowstyle='->', color='#333', lw=1.8,
                                connectionstyle='arc3,rad=0.3'))
    ax.text(1.0, 10.0, '是', fontsize=10, color='green', fontweight='bold')

    # S<=Smax -> 输出Zmed (否)
    ax.annotate('', xy=(7.75, 5.2), xytext=(8.5, 7.6), arrowprops=arrow_kw)
    ax.text(8.8, 6.5, '否', fontsize=10, color='red', fontweight='bold')

    # 层次B -> 输出Zxy (是)
    ax.annotate('', xy=(2.25, 5.2), xytext=(3.5, 6.1), arrowprops=arrow_kw)
    ax.text(2.2, 5.8, '是', fontsize=10, color='green', fontweight='bold')

    # 层次B -> 输出Zmed (否)
    ax.annotate('', xy=(7.75, 5.2), xytext=(6.5, 6.1), arrowprops=arrow_kw)
    ax.text(7.2, 5.8, '否', fontsize=10, color='red', fontweight='bold')

    # 输出 -> 处理下一像素
    ax.annotate('', xy=(5, 3.7), xytext=(2.25, 4.5), arrowprops=arrow_kw)
    ax.annotate('', xy=(5, 3.7), xytext=(7.75, 4.5), arrowprops=arrow_kw)

    # 处理下一像素 -> 结束
    ax.annotate('', xy=(5, 2.2), xytext=(5, 3.0), arrowprops=arrow_kw)

    plt.tight_layout()
    plt.savefig("figure_flowchart.png", dpi=150, bbox_inches='tight')
    plt.show()


if __name__ == "__main__":
    generate_system_architecture()
    generate_adaptive_filter_flowchart()
    print("报告图表已生成！")