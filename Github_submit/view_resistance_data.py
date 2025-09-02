"""
Post-processing script for resistance level analysis
Reads Resistance_data.csv and extracts 16 resistance levels with interpolated values
"""
import numpy as np
import pandas as pd
import os

def load_resistance_data(filename="Resistance_data.csv"):
    """
    Load resistance data from CSV file with Chinese column names
    
    Parameters:
    -----------
    filename : str
        Path to the CSV file (default: Resistance_data.csv)
    
    Returns:
    --------
    data : pandas.DataFrame
        DataFrame containing resistance data with English column names
    """
    print(f"Loading data from: {filename}")
    
    if not os.path.exists(filename):
        raise FileNotFoundError(f"File '{filename}' not found!")
    
    # Read CSV file with Chinese column names
    data = pd.read_csv(filename, encoding='utf-8')
    
    # Rename columns from Chinese to English for consistency
    column_mapping = {
        '激光功率_mW': 'laser_power_mW',
        '最早稳定时间_ns': 'stable_time_ns',
        '最终稳定晶化率': 'stable_crystallization_rate',
        '稳定时电阻_Ohm': 'stable_resistance_Ohm'
    }
    
    # Check if columns exist and rename
    for chinese_col, english_col in column_mapping.items():
        if chinese_col in data.columns:
            data.rename(columns={chinese_col: english_col}, inplace=True)
    
    print(f"Loaded {len(data)} data points")
    print(f"Laser power range: {data['laser_power_mW'].min():.3f} mW to {data['laser_power_mW'].max():.3f} mW")
    print(f"Resistance range: {data['stable_resistance_Ohm'].min():.2e} Ohm to {data['stable_resistance_Ohm'].max():.2e} Ohm")
    
    # Sort data by laser power (ascending) to ensure proper ordering
    data = data.sort_values('laser_power_mW').reset_index(drop=True)
    
    return data

def create_resistance_levels(data, n_levels=16):
    """
    Create n_levels equally spaced resistance values and interpolate corresponding parameters
    
    Parameters:
    -----------
    data : pandas.DataFrame
        DataFrame containing resistance data
    n_levels : int
        Number of resistance levels to create (default: 16)
    
    Returns:
    --------
    df_levels : pandas.DataFrame
        DataFrame containing the resistance levels and interpolated values
    """
    print(f"\n=== Creating {n_levels} Resistance Levels ===")
    
    # Extract arrays from data
    resistance = data['stable_resistance_Ohm'].values
    laser_power = data['laser_power_mW'].values
    time = data['stable_time_ns'].values
    crystallization = data['stable_crystallization_rate'].values
    
    # Find min and max resistance
    R_min = resistance.min()
    R_max = resistance.max()
    
    print(f"Original resistance range: {R_min:.2e} Ohm to {R_max:.2e} Ohm")
    
    # Create n_levels equally spaced resistance values (from max to min)
    R_levels = np.linspace(R_max, R_min, n_levels)
    
    print(f"\nCreating {n_levels} equally spaced resistance levels:")
    print(f"  Level 1 (highest R): {R_levels[0]:.2e} Ohm")
    print(f"  Level {n_levels} (lowest R): {R_levels[-1]:.2e} Ohm")
    print(f"  Spacing: {(R_max - R_min)/(n_levels-1):.2e} Ohm")
    
    # Since resistance decreases with increasing laser power,
    # we need to sort the data properly for interpolation
    
    # Check if resistance is monotonic with respect to laser power
    if not np.all(np.diff(resistance) < 0):
        print("\nNote: Resistance is not strictly monotonic with laser power.")
        print("Using interpolation with proper sorting...")
    
    # Sort by resistance (descending) for interpolation
    sort_idx = np.argsort(resistance)[::-1]
    R_sorted = resistance[sort_idx]
    P_sorted = laser_power[sort_idx]
    t_sorted = time[sort_idx]
    Xf_sorted = crystallization[sort_idx]
    
    # Remove duplicates if any (keep first occurrence)
    unique_idx = np.where(np.diff(R_sorted) != 0)[0]
    unique_idx = np.append(unique_idx, len(R_sorted) - 1)
    
    R_unique = R_sorted[unique_idx]
    P_unique = P_sorted[unique_idx]
    t_unique = t_sorted[unique_idx]
    Xf_unique = Xf_sorted[unique_idx]
    
    # Interpolate values for each resistance level
    P_interp = np.interp(R_levels, R_unique[::-1], P_unique[::-1])  # Reverse for ascending R
    t_interp = np.interp(R_levels, R_unique[::-1], t_unique[::-1])
    Xf_interp = np.interp(R_levels, R_unique[::-1], Xf_unique[::-1])
    
    # Create result DataFrame
    result_data = []
    for i, (R, P, t, Xf) in enumerate(zip(R_levels, P_interp, t_interp, Xf_interp)):
        result_data.append({
            'resistance_level': i + 1,
            'resistance_Ohm': R,
            'laser_power_mW': round(P, 3),  # 3 decimal places as requested
            'stable_time_ns': round(t, 1),  # 1 decimal place for time
            'stable_crystallization_rate': round(Xf, 6)  # 6 decimal places for rate
        })
    
    df_levels = pd.DataFrame(result_data)
    
    # Print summary of interpolated levels
    print("\nInterpolated Resistance Levels Summary:")
    print(f"{'Level':<7} {'Resistance (Ohm)':<15} {'Power (mW)':<12} {'Time (ns)':<12} {'Xf':<10}")
    print("-" * 70)
    for _, row in df_levels.iterrows():
        print(f"{row['resistance_level']:<7} {row['resistance_Ohm']:<15.2e} "
              f"{row['laser_power_mW']:<12.3f} {row['stable_time_ns']:<12.1f} "
              f"{row['stable_crystallization_rate']:<10.6f}")
    
    return df_levels

def save_to_csv(df, output_filename="Rlevels16_segment.csv"):
    """
    Save DataFrame to CSV file
    
    Parameters:
    -----------
    df : pandas.DataFrame
        DataFrame to save
    output_filename : str
        Output filename (default: Rlevels16_segment.csv)
    """
    df.to_csv(output_filename, index=False, encoding='utf-8')
    print(f"\n=== Data Saved Successfully ===")
    print(f"Output file: {output_filename}")
    print(f"Total rows: {len(df)}")
    
    return output_filename

def main():
    """
    Main execution function
    """
    print("=" * 80)
    print("Resistance Level Analysis and Segmentation Tool")
    print("=" * 80)
    
    try:
        # Step 1: Load resistance data
        data = load_resistance_data("Resistance_data.csv")
        
        # Step 2: Create 16 equally spaced resistance levels
        n_levels = 16
        df_levels = create_resistance_levels(data, n_levels)
        
        # Step 3: Save to CSV
        output_file = save_to_csv(df_levels, "Rlevels16_segment.csv")
        
        # Print final summary
        print("\n" + "=" * 80)
        print("Processing Completed Successfully!")
        print("=" * 80)
        print(f"\nSummary Statistics:")
        print(f"  • Number of resistance levels: {n_levels}")
        print(f"  • Resistance range: {df_levels['resistance_Ohm'].min():.2e} to {df_levels['resistance_Ohm'].max():.2e} Ohm")
        print(f"  • Laser power range: {df_levels['laser_power_mW'].min():.3f} to {df_levels['laser_power_mW'].max():.3f} mW")
        print(f"  • Time range: {df_levels['stable_time_ns'].min():.1f} to {df_levels['stable_time_ns'].max():.1f} ns")
        print(f"  • Crystallization rate range: {df_levels['stable_crystallization_rate'].min():.6f} to {df_levels['stable_crystallization_rate'].max():.6f}")
        print(f"\nResults saved to: {output_file}")
        
        return df_levels
        
    except Exception as e:
        print(f"\n[ERROR] An error occurred during processing: {e}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    # Execute main function
    df_result = main()
    
    # Optional: Display first few rows of result
    if df_result is not None:
        print("\n" + "=" * 80)
        print("Preview of Output Data (First 5 Rows):")
        print("=" * 80)
        print(df_result.head().to_string(index=False))