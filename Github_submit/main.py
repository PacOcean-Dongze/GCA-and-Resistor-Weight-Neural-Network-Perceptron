"""
Main Program Module
Links all sub-modules for multiphysics simulation
"""
import numpy as np
import time
import warnings
from scipy.interpolate import RegularGridInterpolator

# Import all modules
from init_params import *
from laser_model import LaserModel
from heat_solver import HeatSolver
from gca_model import GCAModel
from em_fresnel import EMFresnel
from visualization import *

# Suppress warnings
SUPPRESS_WARNINGS = True
if SUPPRESS_WARNINGS:
    warnings.filterwarnings('ignore', category=RuntimeWarning)
    warnings.filterwarnings('ignore', category=UserWarning)
    try:
        warnings.filterwarnings('ignore', category=np.RankWarning)
    except AttributeError:
        pass

def multiphysics_GCA(laser_power=5e-3, enable_viz=False, save_images=False, image_interval=30e-9, 
                    auto_close_figs=True, resume_from_checkpoint=None, allow_interrupt=True):
    """
    This code is used to calculate the laser-induced crystallization on phase change materials
    It combines laser heating, GCA, effective medium theory and Fresnel equations
    Sample structure: 50nm SiN + 30nm GST
    More information can be found in this paper:https://arxiv.org/abs/2107.02035
    Welcome to citing this paper if it is useful for you.
    
    Args:
        laser_power: Laser power in Watts (default: 5e-3 W = 5 mW)
        enable_viz: Enable real-time visualization
        save_images: Save simulation images
        image_interval: Time interval for saving images
        auto_close_figs: Auto close figures after saving
        resume_from_checkpoint: Checkpoint data to resume from
    """
    
    print('More information can be found in this paper:https://arxiv.org/abs/2107.02035.')
    print('Please cite this paper if you fully or partially use it in your paper.')
    print(f'Using laser power: {laser_power*1e3:.1f} mW')
    
    # Initialize parameters
    thermal_params = initialize_thermal_parameters()
    electrical_params = initialize_electrical_parameters()  # NEW
    geom = initialize_geometry()
    optical_params = initialize_optical_parameters()
    gca_params = initialize_gca_parameters()
    
    # Get electrical parameters
    R_amorphous = electrical_params['R_amorphous']
    R_crystalline = electrical_params['R_crystalline']
    
    # Initialize laser model
    laser = LaserModel(Pin=laser_power)
    
    # Initialize geometry and grids
    x, y, z = geom['x'], geom['y'], geom['z']
    X, Y = geom['X'], geom['Y']
    Lx, Ly = geom['Lx'], geom['Ly']
    
    # Calculate laser intensity
    I = laser.calculate_intensity(X, Y, Lx, Ly)
    t_final = laser.t_final
    
    # Initialize temperature field
    T0 = 298.15  # room temperature
    T, Temp = initialize_temperature(x, y, z, T0)
    
    # Initialize save arrays (for compatibility with old code)
    save_arrays, Num_save = initialize_save_arrays(t_final, T0)
    t_heat = save_arrays['t_heat']
    Tmax_heat = save_arrays['Tmax_heat']
    Xf_save = save_arrays['Xf_save']
    t_Xf = save_arrays['t_Xf']
    Reflectivity = save_arrays['Reflectivity']
    Transmissivity = save_arrays['Transmissivity']
    
    # Initialize arrays for timestep data recording (NEW)
    timestep_data = {
        'time': [],           # time in seconds
        'laser_power': [],    # laser power in W
        'resistance': [],     # total resistance in Ohm
        'Xf': []             # crystallization fraction
    }
    
    # Initialize GCA grid
    x_GCA, y_GCA, X_GCA, Y_GCA = initialize_gca_grid(Lx, Ly, gca_params)
    
    # Initialize GCA model
    gca_model = GCAModel(gca_params, gca_params['N'])
    
    # Create analysis mask
    mask = laser.create_analysis_mask(X_GCA, Y_GCA, Lx, Ly)
    
    # Calculate initial crystallized fraction
    Xf = gca_model.calculate_crystallized_fraction(mask)
    Xf_save[0] = Xf
    t_Xf[0] = gca_model.t_total_GCA
    
    # Record initial timestep data (NEW)
    initial_power = laser.Pin * laser.waveform(0)
    initial_resistance = calculate_resistance(Xf, R_amorphous, R_crystalline)
    timestep_data['time'].append(0)
    timestep_data['laser_power'].append(initial_power)
    timestep_data['resistance'].append(initial_resistance)
    timestep_data['Xf'].append(Xf)
    
    # Initialize EM/Fresnel calculator
    em_fresnel = EMFresnel(optical_params, geom['Lz_GST'], geom['Lz_SiN'])
    
    # Calculate initial optical properties
    optical_props = em_fresnel.calculate_optical_properties(Xf)
    Reflectivity[0] = optical_props['Reflectivity']
    Transmissivity[0] = optical_props['Transmissivity']
    Refl = optical_props['Reflectivity']
    alpha_eff = optical_props['alpha_eff']
    
    # Initialize heat solver
    heat_solver = HeatSolver(thermal_params, geom, optical_params)
    
    # Initialize visualization
    viz = Visualization(enable_viz, save_images, image_interval, auto_close_figs)
    if enable_viz:
        viz.setup_realtime_display(gca_model.r, gca_model.phi, x_GCA, y_GCA, Lx, Ly)
    
    # Temperature interpolation for GCA
    F_interp = RegularGridInterpolator((x, y), T[:, :, 0], method='linear', 
                                       bounds_error=False, fill_value=T0)
    points = np.column_stack([X_GCA.ravel(), Y_GCA.ravel()])
    T_GCA = F_interp(points).reshape(X_GCA.shape)
    
    # Initialize initial GCA probabilities
    Pnu, Pgr, Pdi = gca_model.calculate_probabilities(T_GCA)
    
    # Initialize GCA rate coefficients
    gca_model.Cnu = gca_model.N_am * Pnu
    gca_model.Cgr = np.zeros((gca_params['N'], gca_params['N']))
    gca_model.Cdi = np.zeros((gca_params['N'], gca_params['N']))
    
    # Load checkpoint if provided
    if resume_from_checkpoint:
        print("Resuming from checkpoint...")
        t_total_heat = resume_from_checkpoint['simulation_state']['t_total_heat']
        T = resume_from_checkpoint['simulation_state']['T']
        gca_model.r = resume_from_checkpoint['simulation_state']['r']
        gca_model.phi = resume_from_checkpoint['simulation_state']['phi']
        gca_model.t_total_GCA = resume_from_checkpoint['simulation_state']['t_total_GCA']
        gca_model.N_am = resume_from_checkpoint['simulation_state']['N_am']
        gca_model.N_cr = resume_from_checkpoint['simulation_state']['N_cr']
        gca_model.N_phi = resume_from_checkpoint['simulation_state']['N_phi']
        count = resume_from_checkpoint['simulation_state']['count']
        
        t_heat = resume_from_checkpoint['saved_data']['t_heat']
        Tmax_heat = resume_from_checkpoint['saved_data']['Tmax_heat']
        t_Xf = resume_from_checkpoint['saved_data']['t_Xf']
        Xf_save = resume_from_checkpoint['saved_data']['Xf_save']
        Reflectivity = resume_from_checkpoint['saved_data']['Reflectivity']
        Transmissivity = resume_from_checkpoint['saved_data']['Transmissivity']
        
        # Load timestep data if available
        if 'timestep_data' in resume_from_checkpoint:
            timestep_data = resume_from_checkpoint['timestep_data']
        
        if save_images:
            viz.image_count = resume_from_checkpoint['simulation_state']['image_count']
            viz.next_image_time = resume_from_checkpoint['simulation_state']['next_image_time']
        
        print(f"Resumed at {t_total_heat*1e9:.2f} ns ({(t_total_heat/t_final)*100:.1f}% complete)")
    else:
        t_total_heat = 0  # total calculation time
        count = 1
    
    # Time rotation strategy
    dt_select = 1
    dt1 = geom['dt1']
    dt2 = geom['dt2']
    
    # Display parameters
    UPDATE_INTERVAL = 1e-9
    t_show = UPDATE_INTERVAL
    
    # Progress tracking
    progress_interval = t_final / 20
    next_progress = progress_interval
    if resume_from_checkpoint:
        next_progress = ((int(t_total_heat / progress_interval) + 1) * progress_interval)
    
    # Checkpoint saving intervals
    checkpoint_interval = 10e-9
    next_checkpoint_time = checkpoint_interval
    if resume_from_checkpoint:
        next_checkpoint_time = ((int(t_total_heat / checkpoint_interval) + 1) * checkpoint_interval)
    
    print(f"Starting simulation... Total time: {t_final*1e9:.1f} ns")
    if resume_from_checkpoint:
        print(f"Resuming from: {t_total_heat*1e9:.1f} ns")
    start_time = time.time()
    
    # For data saving (compatibility)
    save_interval = 1e-10
    next_save_time = save_interval
    
    if resume_from_checkpoint:
        last_saved = float(np.nanmax(t_heat)) if np.any(np.isfinite(t_heat)) else 0.0
        next_save_time = (int(last_saved / save_interval) + 1) * save_interval
    
    # Debug flags
    DEBUG = False
    last_debug_ns = -1
    last_printed_ns = 0
    
    try:
        # Main simulation loop
        while True:
            # Time rotation strategy
            dt_current = dt_select * dt1 + abs(dt_select - 1) * dt2
            dt_select = (dt_select + 1) % 2
            t_total_heat += dt_current
            
            current_ns = int(t_total_heat * 1e9)
            if current_ns != last_printed_ns:
                print(f"\nSimulation time: {current_ns} ns ")
                last_printed_ns = current_ns
            
            # Automatic checkpoint saving
            if t_total_heat >= next_checkpoint_time:
                print(f"\nAuto-saving checkpoint at {t_total_heat*1e9:.1f} ns...")
                checkpoint_data = {
                    'simulation_state': {
                        't_total_heat': t_total_heat,
                        'T': T,
                        'r': gca_model.r,
                        'phi': gca_model.phi,
                        't_total_GCA': gca_model.t_total_GCA,
                        'N_am': gca_model.N_am,
                        'N_cr': gca_model.N_cr,
                        'N_phi': gca_model.N_phi,
                        'count': count,
                        'image_count': viz.image_count,
                        'next_image_time': viz.next_image_time
                    },
                    'saved_data': {
                        't_heat': t_heat,
                        'Tmax_heat': Tmax_heat,
                        't_Xf': t_Xf,
                        'Xf_save': Xf_save,
                        'Reflectivity': Reflectivity,
                        'Transmissivity': Transmissivity
                    },
                    'timestep_data': timestep_data,  # NEW
                    'metadata': {
                        'Pin': laser.Pin,
                        'timestamp': time.time(),
                        'progress_percent': (t_total_heat / t_final) * 100
                    }
                }
                save_checkpoint(checkpoint_data, laser.Pin)
                next_checkpoint_time += checkpoint_interval
            
            # Heat calculation
            Q = I * (1 - Refl) * laser.waveform(t_total_heat)  # laser heat source
            
            # Solve heat equation
            Temp = heat_solver.solve_heat_step(T, Q, dt_current, alpha_eff)
            
            # Update temperature
            T = Temp.copy()
            
            # Progress reporting
            if t_total_heat >= next_progress:
                progress_percent = (t_total_heat / t_final) * 100
                elapsed_time = time.time() - start_time
                if progress_percent > 0:
                    estimated_total = elapsed_time / (progress_percent / 100)
                    remaining_time = estimated_total - elapsed_time
                    print(f'Time is {t_total_heat*1e9:.2f} ns - Progress: {progress_percent:.1f}% - ETA: {remaining_time:.1f}s')
                next_progress += progress_interval
            
            # GCA calculation
            # Re-sample temperature
            F_interp = RegularGridInterpolator(
                (x, y), T[:, :, 0].copy(), method='linear', bounds_error=False, fill_value=T0
            )
            points = np.column_stack([X_GCA.ravel(), Y_GCA.ravel()])
            T_GCA = F_interp(points).reshape(X_GCA.shape)
            
            # Calculate GCA probabilities
            Pnu, Pgr, Pdi = gca_model.calculate_probabilities(T_GCA)
            
            # Update rate coefficients
            gca_model.Cnu = gca_model.N_am * Pnu
            gca_model.Cnu[gca_model.r == 1] = 0
            gca_model.Cgr = gca_model.N_cr * Pgr
            gca_model.Cgr[gca_model.r == 1] = 0
            gca_model.Cdi = (gca_model.nij - gca_model.N_phi) * Pdi
            gca_model.Cdi[gca_model.r == 0] = 0
            
            # Run GCA step
            gca_model.run_gca_step(t_total_heat, T_GCA, Pnu, Pgr, Pdi)
            
            # Calculate crystallized fraction
            Xf = gca_model.calculate_crystallized_fraction(mask)
            
            # Record timestep data (NEW)
            current_laser_power = laser.Pin * laser.waveform(t_total_heat)
            current_resistance = calculate_resistance(Xf, R_amorphous, R_crystalline)
            timestep_data['time'].append(t_total_heat)
            timestep_data['laser_power'].append(current_laser_power)
            timestep_data['resistance'].append(current_resistance)
            timestep_data['Xf'].append(Xf)
            
            # Save images if needed
            viz.save_image(t_total_heat, gca_model.r, gca_model.phi, Xf, 
                          x_GCA, y_GCA, Lx, Ly, T)
            
            # Update real-time display
            if enable_viz and t_total_heat >= t_show:
                if viz.update_display(t_total_heat, gca_model.r, gca_model.phi, Xf):
                    t_show += UPDATE_INTERVAL * 10
                else:
                    print("Plot window closed by user. Stopping simulation...")
                    break
            
            # Calculate optical properties
            optical_props = em_fresnel.calculate_optical_properties(Xf)
            Refl = optical_props['Reflectivity']
            alpha_eff = optical_props['alpha_eff']
            
            # Save data to arrays (for compatibility)
            if t_total_heat >= next_save_time and count < Num_save:
                Tmax_heat[count] = np.max(T)
                t_heat[count] = t_total_heat
                Xf_save[count] = Xf
                t_Xf[count] = gca_model.t_total_GCA
                Reflectivity[count] = Refl
                Transmissivity[count] = optical_props['Transmissivity']
                count += 1
                next_save_time += save_interval
            
            # Check if finished
            if t_total_heat >= t_final:
                break
    
    except KeyboardInterrupt:
        if allow_interrupt:
            print(f"\n\nSimulation interrupted by user!")
            print(f"Current time: {t_total_heat*1e9:.2f} ns")
            print(f"Progress: {(t_total_heat/t_final)*100:.1f}%")
            
            # Save checkpoint before exit
            print("Saving checkpoint before exit...")
            checkpoint_data = {
                'simulation_state': {
                    't_total_heat': t_total_heat,
                    'T': T,
                    'r': gca_model.r,
                    'phi': gca_model.phi,
                    't_total_GCA': gca_model.t_total_GCA,
                    'N_am': gca_model.N_am,
                    'N_cr': gca_model.N_cr,
                    'N_phi': gca_model.N_phi,
                    'count': count,
                    'image_count': viz.image_count,
                    'next_image_time': viz.next_image_time
                },
                'saved_data': {
                    't_heat': t_heat,
                    'Tmax_heat': Tmax_heat,
                    't_Xf': t_Xf,
                    'Xf_save': Xf_save,
                    'Reflectivity': Reflectivity,
                    'Transmissivity': Transmissivity
                },
                'timestep_data': timestep_data,  # NEW
                'metadata': {
                    'Pin': laser.Pin,
                    'timestamp': time.time(),
                    'progress_percent': (t_total_heat / t_final) * 100
                }
            }
            save_checkpoint(checkpoint_data, laser.Pin)
        else:
            # Re-raise KeyboardInterrupt for power sweep to handle
            raise
    
    # Convert timestep data to numpy arrays for saving
    timestep_arrays = {
        'timestep_time': np.array(timestep_data['time']),
        'timestep_laser_power': np.array(timestep_data['laser_power']),
        'timestep_resistance': np.array(timestep_data['resistance']),
        'timestep_Xf': np.array(timestep_data['Xf'])
    }
    
    # Save final results
    results = {
        't_heat': t_heat,
        'Tmax_heat': Tmax_heat,
        't_Xf': t_Xf,
        'Xf_save': Xf_save,
        'Reflectivity': Reflectivity,
        'Transmissivity': Transmissivity,
        'r_final': gca_model.r,
        'phi_final': gca_model.phi,
        'x_GCA': x_GCA,
        'y_GCA': y_GCA,
        'Lx': Lx,
        'Ly': Ly,
        'w0': laser.w0,
        'mask': mask,
        'T_final': T,
        # Add timestep data to saved results
        **timestep_arrays
    }
    
    filename = f'Pin_{laser.Pin*1e3:.0f}mW.npz'
    np.savez(filename, **results)
    print(f"Simulation data saved to: {filename}")
    print(f"Total timestep data points recorded: {len(timestep_data['time'])}")
    
    print('More information can be found in this paper:https://arxiv.org/abs/2107.02035.')
    print('Please cite this paper if you fully or partially use it in your paper.')
    
    # Close visualization
    viz.close()
    
    print(f"\nSimulation completed in {time.time() - start_time:.1f} seconds!")
    
    return results

def multiphysics_GCA_no_gui(laser_power=5e-3):
    """Run simulation without any GUI components for maximum reliability"""
    print("Running simulation in NO-GUI mode for maximum performance and reliability...")
    print(f"Using laser power: {laser_power*1e3:.1f} mW")
    
    import matplotlib
    matplotlib.use('Agg')
    
    results = multiphysics_GCA(laser_power=laser_power, enable_viz=False)
    
    return results

def power_sweep_simulation(start_power_mw=3.0, end_power_mw=5.0, step_power_mw=0.1, 
                          enable_viz=False, save_images=False, image_interval=30e-9):
    """
    Run simulation for a range of laser powers
    
    Args:
        start_power_mw: Starting laser power in mW
        end_power_mw: Ending laser power in mW  
        step_power_mw: Power step size in mW
        enable_viz: Enable real-time visualization
        save_images: Save simulation images
        image_interval: Time interval for saving images
    """
    print(f"Starting power sweep simulation from {start_power_mw} mW to {end_power_mw} mW")
    print(f"Power step: {step_power_mw} mW")
    
    # Generate power range
    power_range = np.arange(start_power_mw, end_power_mw + step_power_mw, step_power_mw)
    print(f"Total simulations to run: {len(power_range)}")
    print(f"Power values: {power_range} mW")
    
    all_results = {}
    
    for i, power_mw in enumerate(power_range):
        power_w = power_mw * 1e-3  # Convert mW to W
        
        print(f"\n{'='*60}")
        print(f"Simulation {i+1}/{len(power_range)}: {power_mw} mW")
        print(f"{'='*60}")
        
        try:
            # Run simulation for current power
            results = multiphysics_GCA(
                laser_power=power_w,
                enable_viz=enable_viz,
                save_images=save_images,
                image_interval=image_interval,
                auto_close_figs=True,
                allow_interrupt=False  # Let power sweep handle interrupts
            )
            
            # Store results with power as key
            all_results[f"{power_mw:.1f}mW"] = results
            
            print(f"✓ Completed simulation for {power_mw} mW")
            
        except KeyboardInterrupt:
            print(f"\n\nPower sweep interrupted by user!")
            print(f"Stopped at power: {power_mw} mW")
            print(f"Completed simulations: {len(all_results)}/{len(power_range)}")
            
            # Save partial results if any simulations were completed
            if all_results:
                partial_filename = f'power_sweep_partial_{start_power_mw:.1f}to{power_mw:.1f}mW.npz'
                print(f"Saving partial results to: {partial_filename}")
                
                # Create partial combined data
                partial_power_range = [p for p in power_range if f"{p:.1f}mW" in all_results]
                partial_combined_data = {
                    'power_values': np.array(partial_power_range),
                    'max_temperatures': [],
                    'final_crystallization_fractions': [],
                    'final_resistances': [],
                    'final_reflectivities': []
                }
                
                for p in partial_power_range:
                    power_key = f"{p:.1f}mW"
                    if power_key in all_results:
                        results = all_results[power_key]
                        partial_combined_data['max_temperatures'].append(np.max(results['Tmax_heat']))
                        partial_combined_data['final_crystallization_fractions'].append(results['Xf_save'][-1])
                        partial_combined_data['final_resistances'].append(results['timestep_resistance'][-1])
                        partial_combined_data['final_reflectivities'].append(results['Reflectivity'][-1])
                
                # Convert to numpy arrays
                for key in partial_combined_data:
                    if key != 'power_values':
                        partial_combined_data[key] = np.array(partial_combined_data[key])
                
                np.savez(partial_filename, **partial_combined_data)
                print(f"Partial results saved successfully!")
                
                # Create partial summary plot
                try:
                    create_power_sweep_summary_plot(partial_combined_data, partial_filename)
                    print(f"Partial summary plot created!")
                except Exception as e:
                    print(f"Warning: Could not create partial summary plot: {e}")
            
            print("Exiting power sweep...")
            return all_results, None
            
        except Exception as e:
            print(f"✗ Error in simulation for {power_mw} mW: {e}")
            continue
    
    # Save combined results
    combined_filename = f'power_sweep_{start_power_mw:.1f}to{end_power_mw:.1f}mW.npz'
    
    # Extract key data from all results for combined analysis
    combined_data = {
        'power_values': power_range,
        'max_temperatures': [],
        'final_crystallization_fractions': [],
        'final_resistances': [],
        'final_reflectivities': []
    }
    
    for power_mw in power_range:
        power_key = f"{power_mw:.1f}mW"
        if power_key in all_results:
            results = all_results[power_key]
            combined_data['max_temperatures'].append(np.max(results['Tmax_heat']))
            combined_data['final_crystallization_fractions'].append(results['Xf_save'][-1])
            combined_data['final_resistances'].append(results['timestep_resistance'][-1])
            combined_data['final_reflectivities'].append(results['Reflectivity'][-1])
        else:
            combined_data['max_temperatures'].append(np.nan)
            combined_data['final_crystallization_fractions'].append(np.nan)
            combined_data['final_resistances'].append(np.nan)
            combined_data['final_reflectivities'].append(np.nan)
    
    # Convert to numpy arrays
    for key in combined_data:
        if key != 'power_values':
            combined_data[key] = np.array(combined_data[key])
    
    np.savez(combined_filename, **combined_data)
    print(f"\nCombined results saved to: {combined_filename}")
    
    # Create summary plot
    create_power_sweep_summary_plot(combined_data, combined_filename)
    
    return all_results, combined_data

if __name__ == "__main__":
    print("Laser-Induced Crystallization Simulation")
    print("=========================================")
    
    checkpoints = list_available_checkpoints()
    
    if checkpoints:
        print("\nAvailable checkpoints:")
        for i, cp in enumerate(checkpoints):
            print(f"  {i+1}. Pin={cp['Pin']*1e3:.0f}mW, {cp['progress']:.1f}%, {cp['time_ns']:.1f}ns, {time.ctime(cp['timestamp'])}")
        print()
    
    print("Choose simulation mode:")
    print("1: Standard real-time visualization")
    print("2: No real-time visualization (fastest and most reliable)")
    print("3: Save images + display static figures")
    print("4: Test matplotlib backend and exit")
    print("5: Load and visualize previous results")
    if checkpoints:
        print("6: Resume from checkpoint")
    print("7: Power sweep simulation (3-5 mW)")
    
    # Default to option 3 when user simply presses Enter
    max_choice = 7 if checkpoints else 6
    prompt = f"Enter choice (1-{max_choice}) or press Enter for option 3: "
    choice = input(prompt).strip() or "3"
    print("Choice selected:", choice,"\n")
    
    if choice == "4":
        print("Testing matplotlib backends...")
        setup_matplotlib_backend()
        print("Creating test plot...")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots()
        ax.plot([1, 2, 3], [1, 4, 2])
        ax.set_title("Test Plot - If you see this, matplotlib is working!")
        plt.show()
        print("Test complete.")
        
    elif choice == "5":
        filename = input("Enter filename (or press Enter for 'Pin_5mW.npz'): ").strip()
        if not filename:
            filename = None
        load_and_visualize_results(filename)
        
    elif choice == "1":
        print("Running with standard real-time visualization...")
        try:
            results = multiphysics_GCA(enable_viz=True)
        except Exception as e:
            print(f"Visualization failed: {e}")
            print("Falling back to no-GUI mode...")
            results = multiphysics_GCA(enable_viz=False)
            load_and_visualize_results()
        
    elif choice == "3":
        print("Running with image saving mode...")
        custom_interval = input("Enter time interval in ns (or press Enter for 30ns): ").strip()
        if custom_interval:
            try:
                interval_ns = float(custom_interval)
                interval_s = interval_ns * 1e-9
                print(f"Using custom interval: {interval_ns} ns")
            except:
                interval_s = 30e-9
                print("Invalid input, using default 30ns")
        else:
            interval_s = 30e-9
            print("Using default interval: 30ns")
        
        results = multiphysics_GCA(enable_viz=False, save_images=True, 
                                 image_interval=interval_s, auto_close_figs=True)
        
        print("\nSimulation completed! Loading final results...")
        load_and_visualize_results()
        
    elif choice == "6" and checkpoints:
        print("\nResume from checkpoint:")
        for i, cp in enumerate(checkpoints):
            print(f"  {i+1}. Pin={cp['Pin']*1e3:.0f}mW, Progress={cp['progress']:.1f}%, Time={cp['time_ns']:.1f}ns")
        
        try:
            selection = input(f"Select checkpoint (1-{len(checkpoints)}): ").strip()
            idx = int(selection) - 1
            
            if 0 <= idx < len(checkpoints):
                selected_cp = checkpoints[idx]
                checkpoint_data = load_checkpoint(selected_cp['Pin'])
                
                if checkpoint_data:
                    custom_interval = input("Enter time interval in ns (or press Enter for 30ns): ").strip()
                    if custom_interval:
                        try:
                            interval_ns = float(custom_interval)
                            interval_s = interval_ns * 1e-9
                            print(f"Using custom interval: {interval_ns} ns")
                        except:
                            interval_s = 30e-9
                            print("Invalid input, using default 30ns")
                    else:
                        interval_s = 30e-9
                        print("Using default interval: 30ns")
                    
                    results = multiphysics_GCA(
                                            enable_viz=False, save_images=True,
                                             image_interval=interval_s, auto_close_figs=True,
                                             resume_from_checkpoint=checkpoint_data
                                             )
                    print("\nSimulation completed! Loading results...")
                    load_and_visualize_results()
                else:
                    print("Failed to load checkpoint")
            else:
                print("Invalid selection")
                
        except (ValueError, IndexError):
            print("Invalid input")
            
    elif choice == "7":
        print("Running power sweep simulation...")
        print("Default range: 3.0 - 5.0 mW with 0.1 mW steps")
        
        # Get power range from user
        start_power = input("Enter start power in mW (or press Enter for 3.0): ").strip()
        if not start_power:
            start_power = 3.0
        else:
            try:
                start_power = float(start_power)
            except ValueError:
                print("Invalid input, using default 3.0 mW")
                start_power = 3.0
        
        end_power = input("Enter end power in mW (or press Enter for 5.0): ").strip()
        if not end_power:
            end_power = 5.0
        else:
            try:
                end_power = float(end_power)
            except ValueError:
                print("Invalid input, using default 5.0 mW")
                end_power = 5.0
        
        step_power = input("Enter power step in mW (or press Enter for 0.1): ").strip()
        if not step_power:
            step_power = 0.1
        else:
            try:
                step_power = float(step_power)
            except ValueError:
                print("Invalid input, using default 0.1 mW")
                step_power = 0.1
        
        print(f"\nPower sweep parameters:")
        print(f"Start: {start_power} mW")
        print(f"End: {end_power} mW")
        print(f"Step: {step_power} mW")
        
        try:
            # Run power sweep
            all_results, combined_data = power_sweep_simulation(
                start_power_mw=start_power,
                end_power_mw=end_power,
                step_power_mw=step_power,
                enable_viz=False,
                save_images=False
            )
            
            if combined_data is not None:
                print("\nPower sweep completed successfully!")
            else:
                print("\nPower sweep was interrupted!")
                
        except KeyboardInterrupt:
            print(f"\n\nPower sweep interrupted by user!")
            print("Exiting program...")
            exit(0)
        
    else:
        print("Running in no-GUI mode (recommended)...")
        results = multiphysics_GCA(enable_viz=False)
        
        print("\nSimulation completed! Loading results...")
        load_and_visualize_results()
    
    if choice not in ["4", "5"] and 'results' in locals():
        print(f"\nSimulation completed successfully!")
        print(f"Results saved to: Pin_5mW.npz")