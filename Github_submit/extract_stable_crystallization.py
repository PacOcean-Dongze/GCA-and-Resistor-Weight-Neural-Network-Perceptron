#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
提取功率扫描数据中晶化率稳定后的最早时间点和对应电阻值
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter

def calculate_total_resistance(crystallization_rate):
    """
    根据晶化率计算总电阻
    
    参数:
    crystallization_rate: 晶化率 (0-1之间的值)
    
    返回:
    total_resistance: 总电阻值 (Ohm)
    
    计算公式:
    - 晶态电阻: R_c = rho_c * (L / A_c), 其中 A_c = pi * r^2 * Xf
    - 非晶态电阻: R_a = rho_a * (L / A_a), 其中 A_a = pi * r^2 * (1-Xf)
    - 总电阻: R_total = (1/R_a + 1/R_c)^(-1)
    
    参数值:
    - 晶态电阻率: rho_c = 2.5e-5 Ohm*m
    - 非晶态电阻率: rho_a = 1 Ohm*m
    - 长度: L = 30 nm = 30e-9 m
    - 激光 w0 半径: w0 = 0.6 um = 0.6e-6 m
    - 激光 FWHM 半径: r = w0 * sqrt(ln 2 / 2) ≈ 0.353 um
    """
    # 物理参数
    rho_c = 2.5e-5  # 晶态电阻率 (Ohm*m)
    rho_a = 1.0     # 非晶态电阻率 (Ohm*m)
    L = 30e-9        # 长度 (m) - 30 纳米
    w0 = 0.6e-6      # 激光 w0 半径 (m)
    r = w0 * np.sqrt(np.log(2) / 2)  # 激光 FWHM 半径 (m) ≈ 0.353 um
    
    # 计算面积
    pi = np.pi
    total_area = pi * r**2  # 总面积 (m^2)
    
    # 晶态和非晶态面积
    A_c = total_area * crystallization_rate      # 晶态面积
    A_a = total_area * (1 - crystallization_rate)  # 非晶态面积
    
    # 计算晶态和非晶态电阻
    R_c = rho_c * (L / A_c) if A_c > 0 else float('inf')
    R_a = rho_a * (L / A_a) if A_a > 0 else float('inf')
    
    # 计算总电阻 (并联)
    if R_c == float('inf') and R_a == float('inf'):
        total_resistance = float('inf')
    elif R_c == float('inf'):
        total_resistance = R_a
    elif R_a == float('inf'):
        total_resistance = R_c
    else:
        total_resistance = (1/R_a + 1/R_c)**(-1)
    
    return total_resistance

def find_stable_crystallization_time(df, power, tolerance=0.00001, min_stable_points=20):
    """
    找到晶化率真正达到最终稳定状态的时间点
    
    算法说明：
    1. 使用极严格的容差标准 (0.00001) 确保晶化率真正稳定
    2. 要求更多的连续稳定点 (20个) 确保稳定性
    3. 检查整个时间序列的趋势，确保没有明显的长期变化
    4. 只有当晶化率在足够长的时间内几乎不变时，才认为是真正稳定
    """
    df_sorted = df.sort_values('时间步长_ns').reset_index(drop=True)
    
    # 使用Savitzky-Golay滤波器平滑晶化率数据
    if len(df_sorted) > 5:
        try:
            window_length = min(5, len(df_sorted) // 2 * 2 + 1)
            if window_length >= 3:
                smoothed_crystallization = savgol_filter(df_sorted['晶化率'], window_length, 2)
            else:
                smoothed_crystallization = df_sorted['晶化率']
        except:
            smoothed_crystallization = df_sorted['晶化率']
    else:
        smoothed_crystallization = df_sorted['晶化率']
    
    # 计算晶化率的变化率
    crystallization_diff = np.abs(np.diff(smoothed_crystallization))
    
    # 使用极严格的容差标准
    stable_mask = crystallization_diff < tolerance
    
    # 从末尾开始向前搜索，找到最后一个稳定区域
    stable_start_idx = None
    stable_end_idx = None
    
    # 从后往前搜索连续稳定点
    for i in range(len(stable_mask) - 1, -1, -1):
        if stable_mask[i]:
            if stable_end_idx is None:
                stable_end_idx = i + 1  # 因为diff比原数组少一个元素
            stable_start_idx = i
        else:
            # 如果已经找到了足够的稳定点，就停止搜索
            if stable_start_idx is not None and stable_end_idx is not None:
                if stable_end_idx - stable_start_idx >= min_stable_points:
                    break
                else:
                    # 重置，继续搜索
                    stable_start_idx = None
                    stable_end_idx = None
    
    # 检查是否找到了足够的稳定点
    if (stable_start_idx is not None and stable_end_idx is not None and 
        stable_end_idx - stable_start_idx >= min_stable_points):
        
        # 进一步验证稳定性：检查整个时间序列的趋势
        # 计算从稳定区域开始到结束的整体变化
        stable_region = df_sorted.iloc[stable_start_idx:]
        if len(stable_region) >= 5:
            # 计算整个稳定区域的变化范围
            max_change = np.max(stable_region['晶化率']) - np.min(stable_region['晶化率'])
            
            # 如果变化范围太大，说明还没有真正稳定
            if max_change > tolerance * 100:  # 允许100倍的容差变化
                return (None, None, None)
            
            # 计算稳定区域的线性拟合斜率
            x = stable_region['时间步长_ns'].values
            y = stable_region['晶化率'].values
            try:
                slope = np.polyfit(x, y, 1)[0]  # 一次多项式拟合的斜率
                slope_threshold = tolerance * 1e-8  # 极严格的斜率阈值
                
                # 如果斜率太大，说明晶化率还在变化
                if abs(slope) > slope_threshold:
                    return (None, None, None)
            except:
                pass
        
        # 返回稳定区域的起始点（最早稳定时间）
        stable_data = df_sorted.iloc[stable_start_idx]
        
        # 获取最终稳定的晶化率值（最后一个点的值）
        final_crystallization = df_sorted.iloc[-1]['晶化率']
        
        # 根据晶化率计算总电阻
        calculated_resistance = calculate_total_resistance(final_crystallization)
        
        return (stable_data['时间步长_ns'],
                final_crystallization,  # 返回最终稳定的晶化率
                calculated_resistance)  # 返回计算得到的总电阻
    
    else:
        # 如果没有找到稳定区域，说明晶化率还没有稳定
        return (None, None, None)

def analyze_csv_file(csv_filepath):
    """分析CSV文件，提取每个功率下的稳定晶化率数据"""
    print(f"正在分析CSV文件: {csv_filepath}")
    
    try:
        df = pd.read_csv(csv_filepath)
        print(f"成功读取CSV文件，共 {len(df)} 行数据")
    except Exception as e:
        print(f"读取CSV文件失败: {e}")
        return None
    
    # 检查必要的列
    required_columns = ['时间步长_ns', '激光功率_mW', '晶化率', '总电阻_Ohm']
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        print(f"CSV文件缺少必要的列: {missing_columns}")
        return None
    
    # 按功率分组
    power_groups = df.groupby('激光功率_mW')
    print(f"发现 {len(power_groups)} 个不同的激光功率值")
    
    results = []
    
    for power, group_df in power_groups:
        print(f"\n分析功率 {power} mW 的数据...")
        print(f"  数据点数: {len(group_df)}")
        
        # 找到稳定晶化率的时间点
        stable_time, stable_crystallization, stable_resistance = find_stable_crystallization_time(
            group_df, power
        )
        
        # 检查是否找到稳定状态
        if stable_time is not None:
            results.append({
                '激光功率_mW': power,
                '最早稳定时间_ns': stable_time,
                '最终稳定晶化率': stable_crystallization,
                '稳定时电阻_Ohm': stable_resistance
            })
            
            print(f"  [OK] 最早稳定时间: {stable_time:.2f} ns")
            print(f"  [OK] 最终稳定晶化率: {stable_crystallization:.6f}")
            print(f"  [OK] 计算得到的总电阻: {stable_resistance:.6f} Ohm")
        else:
            # 如果未稳定，跳过这个功率，不添加到结果中
            print(f"  [WARN] 晶化率尚未达到最终稳定状态，跳过此功率")
    
    # 创建结果DataFrame
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values('激光功率_mW')
    
    return results_df

def plot_results(results_df, output_dir="."):
    """绘制分析结果图表"""
    if results_df is None or len(results_df) == 0:
        print("没有数据可以绘图")
        return
    
    # 设置中文字体
    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    
    # 创建子图
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # 图1: 最早稳定时间 vs 激光功率
    ax1.plot(results_df['激光功率_mW'], results_df['最早稳定时间_ns'], 'bo-', 
            linewidth=2, markersize=8)
    ax1.set_xlabel('激光功率 (mW)', fontsize=12)
    ax1.set_ylabel('最早稳定时间 (ns)', fontsize=12)
    ax1.set_title('晶化率最早稳定时间 vs 激光功率', fontsize=14)
    ax1.grid(True, alpha=0.3)
    
    # 图2: 最终稳定晶化率 vs 激光功率
    ax2.plot(results_df['激光功率_mW'], results_df['最终稳定晶化率'], 'ro-', 
            linewidth=2, markersize=8)
    ax2.set_xlabel('激光功率 (mW)', fontsize=12)
    ax2.set_ylabel('最终稳定晶化率', fontsize=12)
    ax2.set_title('最终稳定晶化率 vs 激光功率', fontsize=14)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # 保存图表
    plot_filename = os.path.join(output_dir, "crystallization_stability_analysis.png")
    plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
    print(f"图表已保存到: {plot_filename}")
    
    # 显示图表（已注释）
    # plt.show()

def main():
    """主函数"""
    print("晶化率稳定性分析工具")
    print("=" * 50)
    
    # 查找CSV文件（在power_sweep_results文件夹中）
    target_dir = os.path.join(os.path.dirname(__file__), "power_sweep_results")
    
    # 查找CSV文件
    csv_filename = "power_sweep_data_power_sweep_results.csv"
    
    # 检查当前目录
    if os.path.exists(csv_filename):
        csv_filepath = csv_filename
    else:
        # 检查power_sweep_results文件夹
        csv_filepath = os.path.join(target_dir, csv_filename)
        
        if not os.path.exists(csv_filepath):
            print(f"未找到CSV文件: {csv_filename}")
            print(f"当前目录: {os.getcwd()}")
            print(f"尝试查找的路径: {csv_filepath}")
            return
    
    print(f"找到CSV文件: {csv_filepath}")
    
    # 分析CSV文件
    results_df = analyze_csv_file(csv_filepath)
    
    if results_df is None:
        print("分析失败")
        return
    
    # 保存分析结果
    output_filename = "crystallization_stability_results.csv"
    results_df.to_csv(output_filename, index=False, encoding='utf-8-sig')
    print(f"\n分析结果已保存到: {output_filename}")
    
    # 显示结果摘要（已注释）
    # print("\n分析结果摘要:")
    # print("=" * 50)
    # print(results_df.to_string(index=False))
    
    # 绘制图表（已注释）
    # print("\n正在生成图表...")
    # plot_results(results_df)
    
    print("\n分析完成!")

if __name__ == "__main__":
    main()
