#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
提取功率扫描MAT文件数据并生成CSV表格
"""

import os
import glob
import re
import numpy as np
import pandas as pd
from scipy.io import loadmat

def extract_power_from_filename(filename):
    """从文件名中提取功率值（mW）"""
    match = re.search(r'Pin_(\d+\.\d+)mW\.mat', filename)
    if match:
        return float(match.group(1))
    return None

def calculate_total_resistance(crystallization_rate):
    """
    根据晶化率计算总电阻
    
    参数:
    crystallization_rate: 晶化率 (0-1之间的值)
    
    返回:
    total_resistance: 总电阻值 (Ohm)
    
    计算公式:
    - 晶态电阻: R_c = ρ_c × (L / A_c), 其中 A_c = π × r² × Xf
    - 非晶态电阻: R_a = ρ_a × (L / A_a), 其中 A_a = π × r² × (1-Xf)
    - 总电阻: R_total = (1/R_a + 1/R_c)^(-1)
    
    参数值:
    - 晶态电阻率: ρ_c = 2.5×10⁻⁵ Ω·m
    - 非晶态电阻率: ρ_a = 1 Ω·m
    - 长度: L = 30 nm = 30×10⁻⁹ m
    - 激光 w₀ 半径: w0 = 0.6 μm = 0.6×10⁻⁶ m
    - 激光 FWHM 半径: r = w0 × √(ln 2 / 2) ≈ 0.353 μm
    """
    # 物理参数
    rho_c = 2.5e-5  # 晶态电阻率 (Ω·m)
    rho_a = 1.0     # 非晶态电阻率 (Ω·m)
    L = 30e-9        # 长度 (m) - 30 纳米
    w0 = 0.6e-6      # 激光 w₀ 半径 (m)
    r = w0 * np.sqrt(np.log(2) / 2)  # 激光 FWHM 半径 (m) ≈ 0.353 μm
    
    # 计算面积
    pi = np.pi
    total_area = pi * r**2  # 总面积 (m²)
    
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

def load_mat_file(filepath):
    """加载MAT文件并提取数据"""
    try:
        mat_data = loadmat(filepath)
        
        t_heat = mat_data.get('t_heat', np.array([])).flatten()
        Xf_save = mat_data.get('Xf_save', np.array([])).flatten()
        
        if len(t_heat) == 0:
            return None
        
        power_mw = extract_power_from_filename(os.path.basename(filepath))
        if power_mw is None:
            return None
        
        # 计算每个时间点的总电阻
        calculated_resistances = [calculate_total_resistance(xf) for xf in Xf_save]
        
        data = {
            '时间步长_ns': t_heat * 1e9,
            '激光功率_mW': np.full_like(t_heat, power_mw),
            '晶化率': Xf_save,
            '总电阻_Ohm': calculated_resistances
        }
        
        df = pd.DataFrame(data)
        df = df.dropna()
        
        return df
        
    except Exception as e:
        print(f"错误: {filepath}: {e}")
        return None

def main():
    """主函数"""
    print("功率扫描数据提取工具")
    
    # 查找功率扫描结果目录（同根目录下的power_sweep_results文件夹）
    target_dir = os.path.join(os.path.dirname(__file__), "power_sweep_results")
    
    if not os.path.exists(target_dir):
        print(f"目录不存在: {target_dir}")
        print(f"当前工作目录: {os.getcwd()}")
        print(f"尝试查找的目录: {target_dir}")
        return
    
    # 查找所有MAT文件
    mat_files = glob.glob(os.path.join(target_dir, "Pin_*.mat"))
    mat_files.sort(key=lambda x: extract_power_from_filename(os.path.basename(x)) or 0)
    
    print(f"找到 {len(mat_files)} 个MAT文件")
    
    # 处理每个文件
    all_data = []
    
    for filepath in mat_files:
        filename = os.path.basename(filepath)
        power = extract_power_from_filename(filename)
        
        if power is None:
            continue
            
        print(f"处理: {filename} (功率: {power} mW)")
        
        df = load_mat_file(filepath)
        if df is not None:
            all_data.append(df)
            print(f"  ✓ 成功提取 {len(df)} 行数据")
    
    if not all_data:
        print("没有成功处理任何文件")
        return
    
    # 合并所有数据
    combined_df = pd.concat(all_data, ignore_index=True)
    
    print(f"\n总共处理 {len(all_data)} 个文件")
    print(f"合并后总数据行数: {len(combined_df)}")
    
    # 保存CSV文件
    output_filename = "power_sweep_data_power_sweep_results.csv"
    combined_df.to_csv(output_filename, index=False, encoding='utf-8-sig')
    
    print(f"数据已保存到: {output_filename}")
    print(f"总行数: {len(combined_df)}")

if __name__ == "__main__":
    main()
