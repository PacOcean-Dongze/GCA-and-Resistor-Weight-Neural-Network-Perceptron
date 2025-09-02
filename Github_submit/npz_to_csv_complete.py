

import numpy as np
import pandas as pd
import os
import json
import re
from datetime import datetime

def extract_laser_power_from_filename(filename):
    """
    从文件名中提取激光功率
    
    支持的文件名格式:
    - Pin_5mW.npz -> 5.0
    - Pin_3.5mW.npz -> 3.5
    - power_sweep_3.0to5.0mW.npz -> None (功率扫描文件)
    - power_sweep_partial_3.0to4.6mW.npz -> None (部分功率扫描文件)
    """
    basename = os.path.basename(filename)
    
    # 检查是否是功率扫描文件
    if 'power_sweep' in basename:
        return None
    
    # 匹配 Pin_X.XmW.npz 格式
    match = re.search(r'Pin_(\d+\.?\d*)mW', basename)
    if match:
        try:
            power = float(match.group(1))
            return power
        except ValueError:
            return None
    
    return None

def load_npz_data(filename):
    """
    加载npz文件数据，参考main.py和visualization.py的方式
    """
    try:
        print(f"正在加载NPZ文件: {filename}")
        data = np.load(filename)
        
        # 显示所有可用的键
        print(f"NPZ文件包含的键: {list(data.keys())}")
        
        # 提取所有数据
        extracted_data = {}
        
        # 时间序列数据 (1D数组)
        time_series_keys = [
            't_heat', 'Tmax_heat', 't_Xf', 'Xf_save', 
            'Reflectivity', 'Transmissivity',
            'timestep_time', 'timestep_laser_power', 
            'timestep_resistance', 'timestep_Xf',
            'laser_power_w', 'laser_power_mw'
        ]
        
        for key in time_series_keys:
            if key in data:
                extracted_data[key] = data[key]
                print(f"  加载时间序列: {key} - 形状: {data[key].shape}")
        
        # 检查是否包含激光功率信息
        if 'laser_power_mw' in data:
            print(f"  文件中包含激光功率信息: {data['laser_power_mw']} mW")
        elif 'laser_power_w' in data:
            print(f"  文件中包含激光功率信息: {data['laser_power_w']} W")
        else:
            # 如果没有内置功率信息，尝试从文件名提取
            laser_power = extract_laser_power_from_filename(filename)
            if laser_power is not None:
                extracted_data['laser_power_mw'] = laser_power
                print(f"  从文件名提取激光功率: {laser_power} mW")
        
        data.close()
        return extracted_data
        
    except FileNotFoundError:
        print(f"错误: 文件 '{filename}' 未找到")
        return None
    except Exception as e:
        print(f"加载数据时出错: {e}")
        return None

def create_comprehensive_csv(data, output_file):
    """
    创建包含所有时间序列数据的CSV文件
    """
    print(f"\n正在创建综合CSV文件: {output_file}")
    
    # 找到所有1D时间序列数据
    time_series_data = {}
    reference_length = None
    
    # 定义列名映射
    column_names = {
        't_heat': 'Time_Heat_s',
        'Tmax_heat': 'Tmax_K',
        't_Xf': 'Time_Xf_s', 
        'Xf_save': 'Crystallization_Fraction',
        'Reflectivity': 'Reflectivity',
        'Transmissivity': 'Transmissivity',
        'timestep_time': 'Timestep_Time_s',
        'timestep_laser_power': 'Laser_Power_W',
        'timestep_resistance': 'Resistance_Ohm',
        'timestep_Xf': 'Timestep_Xf',
        'laser_power_w': 'Laser_Power_W_Constant',
        'laser_power_mw': 'Laser_Power_mW_Constant'
    }
    
    # 收集所有1D数组
    for key, value in data.items():
        if isinstance(value, np.ndarray) and value.ndim == 1:
            if reference_length is None:
                reference_length = len(value)
                time_series_data[column_names.get(key, key)] = value
            elif len(value) == reference_length:
                time_series_data[column_names.get(key, key)] = value
            else:
                print(f"  跳过 {key}: 长度不匹配 ({len(value)} vs {reference_length})")
    
    # 处理激光功率列（标量值）
    if 'laser_power_mw' in data:
        laser_power = data['laser_power_mw']
        if reference_length is not None:
            # 创建与时间序列相同长度的激光功率数组
            time_series_data['Laser_Power_mW_Constant'] = np.full(reference_length, laser_power)
            print(f"  添加激光功率列: {laser_power} mW (重复 {reference_length} 次)")
    
    # 处理瓦特单位的激光功率列
    if 'laser_power_w' in data:
        laser_power_w = data['laser_power_w']
        if reference_length is not None:
            time_series_data['Laser_Power_W_Constant'] = np.full(reference_length, laser_power_w)
            print(f"  添加激光功率列: {laser_power_w} W (重复 {reference_length} 次)")
    
    if not time_series_data:
        print("没有找到时间序列数据!")
        return None
    
    # 创建DataFrame
    df = pd.DataFrame(time_series_data)
    
    # 保存为CSV
    df.to_csv(output_file, index=False)
    
    print(f"综合CSV文件已保存到: {output_file}")
    print(f"数据形状: {df.shape}")
    print(f"列名: {list(df.columns)}")
    
    # 显示数据预览
    print("\n数据预览 (前5行):")
    print(df.head())
    
    # 显示统计信息
    print("\n数据统计:")
    numeric_columns = df.select_dtypes(include=[np.number]).columns
    print(df[numeric_columns].describe())
    
    return output_file

def convert_npz_to_csv_simple(npz_file):
    """
    简化的NPZ转CSV转换函数 - 只生成一个CSV文件
    """
    print("=" * 60)
    print("简化的NPZ转CSV转换工具")
    print("=" * 60)
    
    # 检查是否是功率扫描文件
    basename = os.path.basename(npz_file)
    if 'power_sweep' in basename:
        print("检测到功率扫描文件，使用特殊处理...")
        return convert_power_sweep_to_csv(npz_file)
    
    # 加载数据
    data = load_npz_data(npz_file)
    if data is None:
        return None
    
    # 创建综合CSV文件（包含所有时间序列数据）
    print("\n创建综合CSV文件...")
    base_name = os.path.splitext(npz_file)[0]
    comprehensive_csv = f"{base_name}_comprehensive.csv"
    
    if create_comprehensive_csv(data, comprehensive_csv):
        print(f"\n转换完成!")
        print(f"生成文件: {comprehensive_csv}")
        print("这个文件包含了所有时间序列数据，列名清晰易懂")
        return comprehensive_csv
    else:
        print("转换失败!")
        return None

def convert_power_sweep_to_csv(npz_file):
    """
    处理功率扫描文件的特殊转换函数
    """
    print(f"正在处理功率扫描文件: {npz_file}")
    
    try:
        data = np.load(npz_file)
        
        # 检查是否包含功率扫描数据
        if 'power_values' not in data:
            print("错误: 这不是一个有效的功率扫描文件")
            return None
        
        # 提取功率扫描数据
        power_values = data['power_values']
        max_temperatures = data.get('max_temperatures', [])
        final_crystallization_fractions = data.get('final_crystallization_fractions', [])
        final_resistances = data.get('final_resistances', [])
        final_reflectivities = data.get('final_reflectivities', [])
        
        # 创建功率扫描DataFrame
        power_sweep_data = {
            'Laser_Power_mW': power_values,
            'Max_Temperature_K': max_temperatures,
            'Final_Crystallization_Fraction': final_crystallization_fractions,
            'Final_Resistance_Ohm': final_resistances,
            'Final_Reflectivity': final_reflectivities
        }
        
        df = pd.DataFrame(power_sweep_data)
        
        # 保存CSV文件
        base_name = os.path.splitext(npz_file)[0]
        csv_file = f"{base_name}_summary.csv"
        df.to_csv(csv_file, index=False)
        
        print(f"功率扫描总结文件已保存: {csv_file}")
        print(f"数据形状: {df.shape}")
        print(f"功率范围: {power_values[0]:.1f} - {power_values[-1]:.1f} mW")
        
        # 显示数据预览
        print("\n功率扫描数据预览:")
        print(df.head())
        
        data.close()
        return csv_file
        
    except Exception as e:
        print(f"处理功率扫描文件时出错: {e}")
        return None

def main():
    """主函数"""
    # 查找所有npz文件
    npz_files = [f for f in os.listdir('.') if f.endswith('.npz')]
    
    if not npz_files:
        print("当前目录中没有找到.npz文件")
        return
    
    print(f"找到 {len(npz_files)} 个.npz文件:")
    for i, file in enumerate(npz_files, 1):
        print(f"  {i}. {file}")
    
    # 处理所有文件
    for npz_file in npz_files:
        print(f"\n{'='*60}")
        print(f"处理文件: {npz_file}")
        print(f"{'='*60}")
        
        try:
            result = convert_npz_to_csv_simple(npz_file)
            if result:
                print(f"✓ 成功转换: {npz_file} -> {result}")
            else:
                print(f"✗ 转换失败: {npz_file}")
        except Exception as e:
            print(f"✗ 处理文件时出错 {npz_file}: {e}")
    
    print(f"\n{'='*60}")
    print("所有文件处理完成!")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()
