"""
Visualization Module
Contains real-time display, image saving and results visualization functions
"""
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import os
import time
import pickle
import warnings
from matplotlib.colors import BoundaryNorm

# --- Discrete rainbow colormap for grain orientations ---
N_BINS = 64  # number of discrete color bins; increase to 128/256 for even more separation
CMAP_GRAINS = matplotlib.cm.get_cmap('hsv', N_BINS).copy()
CMAP_GRAINS.set_bad(color='#00194a')  # deep blue for masked amorphous pixels

# Orientation φ in [0, π]: create equal-width bins and a matching normalizer
PHI_BOUNDS = np.linspace(0, np.pi, N_BINS + 1)
PHI_NORM = BoundaryNorm(PHI_BOUNDS, CMAP_GRAINS.N)

def setup_matplotlib_backend():
    """Setup the best matplotlib backend for real-time plotting"""
    backends_to_try = ['Qt5Agg', 'TkAgg', 'Qt4Agg', 'GTKAgg']
    
    for backend in backends_to_try:
        try:
            matplotlib.use(backend, force=True)
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots()
            plt.close(fig)
            print(f"Using matplotlib backend: {backend}")
            return True
        except:
            continue
    
    print("Warning: No interactive backend found, using default")
    return False

class Visualization:
    def __init__(self, enable_viz=False, save_images=False, image_interval=30e-9, auto_close_figs=True):
        """Initialize visualization module"""
        self.enable_viz = enable_viz
        self.save_images = save_images
        self.image_interval = image_interval
        self.auto_close_figs = auto_close_figs
        self.next_image_time = image_interval
        self.image_count = 0
        self.last_update_time = time.time()
        
        # Setup display
        self.fig = None
        self.ax = None
        self.hImage1 = None
        self.background = None
        self.mapflag = 1
        
        if save_images:
            self.setup_image_directory()
    
    def setup_image_directory(self, Pin=5e-3):
        """Setup directory for saving images"""
        self.output_dir = f"crystallization_images_Pin{Pin*1e3:.0f}mW"
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)
        print(f"Images will be saved to: {self.output_dir}/")
    
    def setup_realtime_display(self, r, phi, x_GCA, y_GCA, Lx, Ly):
        """Setup real-time display"""
        if not self.enable_viz:
            return
        
        print("Setting up real-time visualization...")
        plt.ion()
        self.fig = plt.figure(figsize=(10, 8))
        self.ax = self.fig.add_subplot(111)
        
        # Use a masked array: hide amorphous pixels (r==0), shown as deep blue via set_bad
        c = np.ma.masked_where(r == 0, phi)

        extent = [(x_GCA[0] - Lx/2)*1e6, (x_GCA[-1] - Lx/2)*1e6,
                (y_GCA[0] - Ly/2)*1e6, (y_GCA[-1] - Ly/2)*1e6]

        # Discrete rainbow map, no colorbar
        self.hImage1 = self.ax.imshow(
            c, extent=extent, cmap=CMAP_GRAINS, norm=PHI_NORM,
            interpolation='nearest', animated=True
        ) #vmin=0, vmax=np.pi
        self.ax.set_xlabel('X direction (um)')
        self.ax.set_ylabel('Y direction (um)')
        self.ax.set_title('Time = 0 ns')
        self.ax.set_aspect('equal')
        
               
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()
        plt.show(block=False)
        
        try:
            self.background = self.fig.canvas.copy_from_bbox(self.ax.bbox)
        except:
            self.background = None
    
    def update_display(self, t_total_heat, r, phi, Xf, UPDATE_INTERVAL=1e-9):
        """Update real-time display"""
        if not self.enable_viz or self.fig is None:
            return False
        
        if not plt.fignum_exists(self.fig.number):
            return False
        
        current_time = time.time()
        if current_time - self.last_update_time < 0.1:
            return True
        
        try:
            # Update masked orientation map
            c = np.ma.masked_where(r == 0, phi)
            
            if self.background is not None:
                self.fig.canvas.restore_region(self.background)
            
            self.hImage1.set_array(c)
            self.ax.set_title(f'Time = {t_total_heat*1e9:.2f} ns, Xf = {Xf:.4f}')
            
            if Xf > 0 and self.mapflag:
                self.hImage1.set_cmap(CMAP_GRAINS)
                self.hImage1.set_norm(PHI_NORM)
                #self.hImage1.set_clim(0, np.pi)
                self.mapflag = 0
                print("Crystallization started! Colormap changed to show grain orientations.")
            elif Xf == 0 and self.mapflag == 0:
                #self.hImage1.set_cmap('Blues')
                self.mapflag = 1
            
            if self.background is not None:
                self.ax.draw_artist(self.hImage1)
                self.fig.canvas.blit(self.ax.bbox)
            else:
                self.fig.canvas.draw()
            
            self.fig.canvas.flush_events()
            
            self.last_update_time = current_time
            return True
            
        except Exception as e:
            print(f"Visualization error: {e}")
            return False
    
    def save_image(self, t_total_heat, r, phi, Xf, x_GCA, y_GCA, Lx, Ly, T):
        """Save image of current state"""
        if not self.save_images:
            return
        
        if t_total_heat < self.next_image_time:
            return
        
        try:
            display_fig, display_ax = plt.subplots(figsize=(12, 10))
            
            # Grain orientation image with discrete rainbow; amorphous is deep blue
            c = np.ma.masked_where(r == 0, phi)
            
            extent = [(x_GCA[0] - Lx/2)*1e6, (x_GCA[-1] - Lx/2)*1e6,
                      (y_GCA[0] - Ly/2)*1e6, (y_GCA[-1] - Ly/2)*1e6]
            
            if Xf > 0:
                #im = display_ax.imshow(c, extent=extent, cmap='viridis')
                im = display_ax.imshow(
                    c, extent=extent, cmap=CMAP_GRAINS, norm=PHI_NORM,
                    interpolation='nearest'
            )
                #cbar_label = 'Grain Orientation (rad)'
                title_text = f'Time = {t_total_heat*1e9:.1f} ns, Xf = {Xf:.4f}\nCrystallization Pattern'
                crystal_status = "Crystallizing!"
            else:
                im = display_ax.imshow(r, extent=extent, cmap='Blues')
                #cbar_label = 'Crystallization State'
                title_text = f'Time = {t_total_heat*1e9:.1f} ns, Xf = {Xf:.4f}\nAmorphous State'
                crystal_status = "Amorphous"
            
            display_ax.set_title(title_text, fontsize=14, fontweight='bold')
            display_ax.set_xlabel('X direction (um)', fontsize=12)
            display_ax.set_ylabel('Y direction (um)', fontsize=12)
            display_ax.set_aspect('equal')
            
            #cbar = plt.colorbar(im, ax=display_ax)
            #cbar.set_label(cbar_label, fontsize=12)
            
            max_temp = np.max(T)
            info_text = f"""Status: {crystal_status}
Max Temp: {max_temp:.1f} K
Image #{self.image_count + 1}"""
            
            display_ax.text(0.02, 0.98, info_text, 
                           transform=display_ax.transAxes, fontsize=10, 
                           verticalalignment='top', 
                           bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
            
            plt.show(block=False)
            plt.pause(0.1)
            
            filename = f"{self.output_dir}/crystallization_{self.image_count:04d}_{t_total_heat*1e9:.1f}ns.png"
            display_fig.savefig(filename, dpi=300, bbox_inches='tight')
            
            if self.auto_close_figs:
                plt.pause(2)
                plt.close(display_fig)
            
            self.image_count += 1
            self.next_image_time += self.image_interval
            
            print(f"Image #{self.image_count}: Time = {t_total_heat*1e9:.1f} ns, Xf = {Xf:.4f}")
            
        except Exception as e:
            print(f"Error creating/saving image: {e}")
    
    def close(self):
        """Close visualization"""
        if self.enable_viz and self.fig is not None:
            plt.ioff()
            plt.show()

def save_checkpoint(checkpoint_data, Pin):
    """Save simulation checkpoint"""
    checkpoint_file = f'checkpoint_Pin{Pin*1e3:.0f}mW.pkl'
    try:
        with open(checkpoint_file, 'wb') as f:
            pickle.dump(checkpoint_data, f)
        
        summary_file = f'checkpoint_summary_Pin{Pin*1e3:.0f}mW.txt'
        with open(summary_file, 'w') as f:
            f.write(f"Simulation Checkpoint Summary\n")
            f.write(f"============================\n")
            f.write(f"Laser Power: {Pin*1e3:.1f} mW\n")
            f.write(f"Progress: {checkpoint_data['metadata']['progress_percent']:.1f}%\n")
            f.write(f"Current Time: {checkpoint_data['simulation_state']['t_total_heat']*1e9:.2f} ns\n")
            f.write(f"Saved at: {time.ctime()}\n")
            f.write(f"Checkpoint file: {checkpoint_file}\n")
        
        print(f"\nCheckpoint saved!")
        print(f"File: {checkpoint_file}")
        print(f"Progress: {checkpoint_data['metadata']['progress_percent']:.1f}%")
        print(f"Current time: {checkpoint_data['simulation_state']['t_total_heat']*1e9:.2f} ns")
        return True
        
    except Exception as e:
        print(f"Error saving checkpoint: {e}")
        return False

def load_checkpoint(Pin):
    """Load simulation checkpoint"""
    checkpoint_file = f'checkpoint_Pin{Pin*1e3:.0f}mW.pkl'
    
    if not os.path.exists(checkpoint_file):
        return None
        
    try:
        with open(checkpoint_file, 'rb') as f:
            checkpoint_data = pickle.load(f)
        
        print(f"\nCheckpoint found!")
        print(f"File: {checkpoint_file}")
        print(f"Progress: {checkpoint_data['metadata']['progress_percent']:.1f}%")
        print(f"Saved time: {checkpoint_data['simulation_state']['t_total_heat']*1e9:.2f} ns")
        print(f"Saved at: {time.ctime(checkpoint_data['metadata']['timestamp'])}")
        
        return checkpoint_data
        
    except Exception as e:
        print(f"Error loading checkpoint: {e}")
        return None

def list_available_checkpoints():
    """List all available checkpoint files"""
    checkpoint_files = []
    for file in os.listdir('.'):
        if file.startswith('checkpoint_Pin') and file.endswith('.pkl'):
            try:
                with open(file, 'rb') as f:
                    data = pickle.load(f)
                checkpoint_files.append({
                    'file': file,
                    'Pin': data['metadata']['Pin'],
                    'progress': data['metadata']['progress_percent'],
                    'time_ns': data['simulation_state']['t_total_heat'] * 1e9,
                    'timestamp': data['metadata']['timestamp']
                })
            except:
                continue
    
    return sorted(checkpoint_files, key=lambda x: x['timestamp'], reverse=True)

def load_and_visualize_results(filename=None):
    """Load and visualize simulation results"""
    if filename is None:
        filename = 'Pin_5mW.npz'
    
    try:
        print(f"Loading simulation data from: {filename}")
        data = np.load(filename)
        
        t_heat = data['t_heat']
        Tmax_heat = data['Tmax_heat']
        t_Xf = data['t_Xf']
        Xf_save = data['Xf_save']
        Reflectivity = data['Reflectivity']
        Transmissivity = data['Transmissivity']
        
        if 'r_final' in data:
            r_final = data['r_final']
            phi_final = data['phi_final']
            x_GCA = data['x_GCA']
            y_GCA = data['y_GCA']
            Lx = float(data['Lx'])
            Ly = float(data['Ly'])
            w0 = float(data['w0'])
            mask = data['mask']
            
            #plt.figure(figsize=(8, 8))
            
            # Plot 1: Final crystallization pattern
            #plt.subplot(2, 3, 1)
            #c = phi_final.copy()
            #c[r_final == 0] = 0
            c = np.ma.masked_where(r_final == 0, phi_final)
            
            extent = [(x_GCA[0] - Lx/2)*1e6, (x_GCA[-1] - Lx/2)*1e6,
                      (y_GCA[0] - Ly/2)*1e6, (y_GCA[-1] - Ly/2)*1e6]
            
            final_Xf = np.sum(r_final * mask) / np.sum(mask)
            
            valid_th = np.isfinite(t_heat)
            time_ns = float(t_heat[valid_th][-1] * 1e9) if np.any(valid_th) else 0.0
            
            plt.figure(figsize=(8, 8))
            plt.imshow(
                c,
                extent=extent,
                cmap=CMAP_GRAINS,   # discrete rainbow colormap
                norm=PHI_NORM,      # BoundaryNorm with bins in [0, π]
                interpolation='nearest'
            )  # IMPORTANT: do NOT pass vmin/vmax when norm is given

            plt.title(f'Time = {time_ns:.2f} ns, Xf = {final_Xf:.4f}\nFinal Crystallization')
            plt.xlabel('X direction (μm)')
            plt.ylabel('Y direction (μm)')
            plt.gca().set_aspect('equal')   # keep square pixels
            # No colorbar for the grain-orientation map by design

            plt.tight_layout()
            plt.show()
        else:
            print("No final grain data in file (r_final / phi_final missing). Nothing to plot.")
            
            """
            if final_Xf > 0:
                im1 = plt.imshow(c, extent=extent, cmap='viridis')
                im1 = plt.imshow(
                    c, extent=extent, cmap=CMAP_GRAINS, norm=PHI_NORM,
                    interpolation='nearest'
                )
                #plt.colorbar(im1, label='Grain Orientation (rad)')
                plt.title(f'Final Crystallization Pattern\nXf = {final_Xf:.4f}')
            else:
                im1 = plt.imshow(r_final, extent=extent, cmap='Blues')
                #plt.colorbar(im1, label='Crystallization State')
                plt.title(f'Final State (No Crystallization)\nXf = {final_Xf:.4f}')
            
            plt.xlabel('X direction (um)')
            plt.ylabel('Y direction (um)')
            plt.axis('equal')
            
            # Plot 2: Crystallization state
            plt.subplot(2, 3, 2)
            im2 = plt.imshow(r_final, extent=extent, cmap='RdYlBu_r')
            plt.colorbar(im2, label='Crystalline (1) / Amorphous (0)')
            plt.title('Crystallization State')
            plt.xlabel('X direction (um)')
            plt.ylabel('Y direction (um)')
            plt.axis('equal')
            
            # Plot 3: Analysis mask
            plt.subplot(2, 3, 3)
            im3 = plt.imshow(mask, extent=extent, cmap='gray')
            plt.colorbar(im3, label='Analysis Region')
            plt.title('Analysis Mask (Laser FWHM)')
            plt.xlabel('X direction (um)')
            plt.ylabel('Y direction (um)')
            plt.axis('equal')
            
            subplot_start = 4
        else:
            plt.figure(figsize=(15, 10))
            subplot_start = 1
            final_Xf = None
        
        # Plot 4: Temperature evolution
        plt.subplot(2, 3, subplot_start)
        valid_mask = ~np.isnan(t_heat)
        plt.plot(t_heat[valid_mask] * 1e9, Tmax_heat[valid_mask], 'b-', linewidth=2)
        plt.xlabel('Time (ns)')
        plt.ylabel('Max Temperature (K)')
        plt.title('Temperature Evolution')
        plt.grid(True, alpha=0.3)
        
        # Plot 5: Crystallization progress
        plt.subplot(2, 3, subplot_start + 1)
        valid_mask = ~np.isnan(t_Xf)
        plt.plot(t_Xf[valid_mask] * 1e9, Xf_save[valid_mask], 'g-', linewidth=2)
        plt.xlabel('Time (ns)')
        plt.ylabel('Crystallized Fraction')
        plt.title('Crystallization Progress')
        plt.grid(True, alpha=0.3)
        
        # Plot 6: Optical properties
        plt.subplot(2, 3, subplot_start + 2)
        valid_mask = ~np.isnan(t_heat)
        plt.plot(t_heat[valid_mask] * 1e9, Reflectivity[valid_mask], 'r-', 
                linewidth=2, label='Reflectivity')
        plt.plot(t_heat[valid_mask] * 1e9, Transmissivity[valid_mask], 'orange', 
                linewidth=2, label='Transmissivity')
        plt.xlabel('Time (ns)')
        plt.ylabel('Optical Properties')
        plt.title('Optical Response')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        print("\n" + "="*50)
        print("SIMULATION SUMMARY")
        print("="*50)
        if final_Xf is not None:
            print(f"Final crystallized fraction: {final_Xf:.4f}")
        
        max_temp = np.nanmax(Tmax_heat)
        max_temp_time = t_heat[np.nanargmax(Tmax_heat)] * 1e9 if not np.all(np.isnan(t_heat)) else 0
        print(f"Maximum temperature: {max_temp:.1f} K at {max_temp_time:.2f} ns")
        
        final_Xf_time_series = Xf_save[~np.isnan(Xf_save)]
        if len(final_Xf_time_series) > 0:
            print(f"Final Xf from time series: {final_Xf_time_series[-1]:.4f}")
        
        print(f"Simulation file: {filename}")
        print("="*50)
        """
        
        return data
        
    except FileNotFoundError:
        print(f"Error: File '{filename}' not found.")
        return None
    except Exception as e:
        print(f"Error loading data: {e}")
        return None

def create_power_sweep_summary_plot(combined_data, filename):
    """
    Create summary plots for power sweep simulation results
    
    Args:
        combined_data: Dictionary containing power sweep data
        filename: Output filename for the plot
    """
    print("Creating power sweep summary plots...")
    
    # Extract data
    power_values = combined_data['power_values']
    max_temperatures = combined_data['max_temperatures']
    final_crystallization_fractions = combined_data['final_crystallization_fractions']
    final_resistances = combined_data['final_resistances']
    final_reflectivities = combined_data['final_reflectivities']
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle(f'Power Sweep Summary ({power_values[0]:.1f}-{power_values[-1]:.1f} mW)', fontsize=16)
    
    # Plot 1: Maximum Temperature vs Power
    ax1 = axes[0, 0]
    valid_mask = ~np.isnan(max_temperatures)
    if np.any(valid_mask):
        ax1.plot(power_values[valid_mask], max_temperatures[valid_mask], 'ro-', linewidth=2, markersize=6)
    ax1.set_xlabel('Laser Power (mW)')
    ax1.set_ylabel('Maximum Temperature (K)')
    ax1.set_title('Temperature Response')
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Final Crystallization Fraction vs Power
    ax2 = axes[0, 1]
    valid_mask = ~np.isnan(final_crystallization_fractions)
    if np.any(valid_mask):
        ax2.plot(power_values[valid_mask], final_crystallization_fractions[valid_mask], 'go-', linewidth=2, markersize=6)
    ax2.set_xlabel('Laser Power (mW)')
    ax2.set_ylabel('Final Crystallization Fraction')
    ax2.set_title('Crystallization Response')
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Final Resistance vs Power
    ax3 = axes[1, 0]
    valid_mask = ~np.isnan(final_resistances)
    if np.any(valid_mask):
        ax3.plot(power_values[valid_mask], final_resistances[valid_mask], 'bo-', linewidth=2, markersize=6)
    ax3.set_xlabel('Laser Power (mW)')
    ax3.set_ylabel('Final Resistance (Ω)')
    ax3.set_title('Electrical Response')
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Final Reflectivity vs Power
    ax4 = axes[1, 1]
    valid_mask = ~np.isnan(final_reflectivities)
    if np.any(valid_mask):
        ax4.plot(power_values[valid_mask], final_reflectivities[valid_mask], 'mo-', linewidth=2, markersize=6)
    ax4.set_xlabel('Laser Power (mW)')
    ax4.set_ylabel('Final Reflectivity')
    ax4.set_title('Optical Response')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save plot
    plot_filename = filename.replace('.npz', '_summary_plot.png')
    plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
    print(f"Power sweep summary plot saved to: {plot_filename}")
    
    # Show plot
    plt.show()
    
    # Print summary statistics
    print("\n" + "="*60)
    print("POWER SWEEP SUMMARY STATISTICS")
    print("="*60)
    print(f"Power range: {power_values[0]:.1f} - {power_values[-1]:.1f} mW")
    print(f"Total simulations: {len(power_values)}")
    print(f"Successful simulations: {np.sum(~np.isnan(max_temperatures))}")
    
    if np.any(~np.isnan(max_temperatures)):
        print(f"Temperature range: {np.nanmin(max_temperatures):.1f} - {np.nanmax(max_temperatures):.1f} K")
    if np.any(~np.isnan(final_crystallization_fractions)):
        print(f"Crystallization range: {np.nanmin(final_crystallization_fractions):.4f} - {np.nanmax(final_crystallization_fractions):.4f}")
    if np.any(~np.isnan(final_resistances)):
        print(f"Resistance range: {np.nanmin(final_resistances):.2e} - {np.nanmax(final_resistances):.2e} Ω")
    if np.any(~np.isnan(final_reflectivities)):
        print(f"Reflectivity range: {np.nanmin(final_reflectivities):.4f} - {np.nanmax(final_reflectivities):.4f}")
    print("="*60)