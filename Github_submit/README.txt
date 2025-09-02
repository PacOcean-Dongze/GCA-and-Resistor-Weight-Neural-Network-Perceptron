================================================================================
MULTIPHYSICS SIMULATION AND NEURAL NETWORK PACKAGE
================================================================================

OVERVIEW
--------
This package contains two main components:

1. MNIST Neural Network with Differential Pair Quantization
   - Hardware-oriented neural network for digit recognition
   - Quantized weights using differential resistor pairs
   - Suitable for analog computing implementations

2. Laser-Induced Crystallization Simulation
   - Multiphysics simulation of phase change materials (GST)
   - Combines laser heating, crystallization kinetics, and optical properties
   - Real-time visualization and checkpoint capabilities

INSTALLATION
------------
1. Install Python 3.7 or higher
2. Install required packages:
   pip install -r requirements.txt
   
   OR for neural network only:
   pip install -r requirements_nn.txt

3. For the neural network component, download MNIST data files:
   - train-images-idx3-ubyte.gz
   - train-labels-idx1-ubyte.gz
   - t10k-images-idx3-ubyte.gz
   - t10k-labels-idx1-ubyte.gz
   
   Place these files in the same directory as the scripts.

NEURAL NETWORK COMPONENT
------------------------

Files:
- mnist_quantized_nnV4.py: Main training script with differential pair quantization
- predict_mnist.py: Prediction script for trained models
- Rlevels16_segment.csv: Resistor values for hardware implementation

Usage:
1. Train the network:
   python mnist_quantized_nnV4.py
   
   This will:
   - Train a neural network on MNIST dataset
   - Apply differential pair quantization
   - Generate hardware configuration files
   - Save weights to mnist_weights.pkl

2. Make predictions:
   python predict_mnist.py
   
   This will:
   - Create a "predict_digits" folder (if it doesn't exist)
   - Process all images in that folder
   - Output digit predictions with confidence scores
   
   Supported image formats: PNG, JPG, JPEG, BMP, GIF, TIFF, WEBP

Features:
- Differential pair implementation: Each weight W = R_positive - R_negative
- Hardware-ready quantization with 16 resistor levels
- Automatic image preprocessing and digit recognition
- Training history and accuracy visualization
- Quantization loss analysis

CRYSTALLIZATION SIMULATION COMPONENT
-----------------------------------

Files:
- main.py: Main simulation launcher
- init_params.py: Parameter initialization
- laser_model.py: Laser intensity and waveform models
- heat_solver.py: Heat conduction equation solver
- gca_model.py: Grain Crystallization Algorithm
- em_fresnel.py: Electromagnetic and Fresnel calculations
- visualization.py: Real-time visualization and data saving
- view_resistance_data.py: Resistance data analysis
- npz_to_csv_complete.py: NPZ to CSV conversion tool with laser power extraction

Usage:
1. Run the simulation:
   python main.py
   
2. Choose simulation mode:
   - Option 1: Real-time visualization (interactive)
   - Option 2: No GUI mode (fastest, most reliable)
   - Option 3: Image saving mode (recommended)
   - Option 4: Test matplotlib backend
   - Option 5: Load and visualize previous results
   - Option 6: Resume from checkpoint
   - Option 7: Power sweep simulation (3-5 mW range)

Simulation Features:
- Multiphysics coupling: Heat transfer + Crystallization + Optics
- GST (Ge2Sb2Te5) phase change material modeling
- Laser heating with Gaussian beam profile
- GCA crystallization kinetics
- Effective Medium Theory for optical properties
- Fresnel equations for reflectivity/transmissivity
- Real-time visualization of crystallization process
- Automatic checkpoint saving and resume capability
- Timestep data recording for electrical resistance analysis
- Power sweep simulation for parameter optimization
- Laser power data embedded in NPZ files
- Comprehensive CSV export with laser power information

Power Sweep Simulation:
- Automatically runs simulations across a range of laser powers
- Configurable start, end, and step power values
- Generates combined results file with summary statistics
- Creates summary plots showing power-dependent responses
- Useful for finding optimal laser power parameters

Usage:
1. Run main.py and select Option 7
2. Enter power range parameters:
   - Start power (default: 3.0 mW)
   - End power (default: 5.0 mW)
   - Step size (default: 0.1 mW)
3. Wait for all simulations to complete
4. Review summary plots and combined results

Output:
- Individual simulation files: Pin_X.XmW.npz
- Combined results: power_sweep_X.XtoY.YmW.npz
- Summary plots: power_sweep_X.XtoY.YmW_summary_plot.png
- Statistics: Temperature, crystallization, resistance, reflectivity vs power
- CSV files: *_comprehensive.csv (time series), *_summary.csv (power sweep)

Key Parameters:
- Sample structure: 30nm GST + 50nm SiN
- Laser wavelength: 660nm
- Pulse width: 300ns
- Default power: 5mW (configurable)
- Power sweep range: 3-5 mW (customizable)
- Simulation grid: 400x400 for GCA, non-uniform for heat

CSV CONVERSION TOOL
-------------------

Files:
- npz_to_csv_complete.py: Automatic NPZ to CSV conversion

Usage:
1. Run the conversion tool:
   python npz_to_csv_complete.py
   
   This will:
   - Find all .npz files in the current directory
   - Convert each file to comprehensive CSV format
   - Extract laser power information from NPZ files
   - Handle both individual simulations and power sweep files
   - Generate summary statistics and data previews

Features:
- Automatic laser power extraction from NPZ files
- Support for individual simulation files (Pin_*.npz)
- Special handling for power sweep files (power_sweep_*.npz)
- Comprehensive time series data export
- Clear column naming with units
- Data validation and error handling
- Backward compatibility with older NPZ files

CSV Output Columns:
- Time_Heat_s: Heat simulation time
- Tmax_K: Maximum temperature
- Crystallization_Fraction: Crystallized fraction
- Reflectivity/Transmissivity: Optical properties
- Laser_Power_W_Constant: Constant laser power (W)
- Laser_Power_mW_Constant: Constant laser power (mW)
- Laser_Power_W: Time-varying laser power (W)
- Resistance_Ohm: Electrical resistance
- Timestep_Time_s: Timestep recording time

OUTPUT FILES
------------

Neural Network:
- mnist_weights.pkl: Trained network weights and configuration
- differential_results.json: Complete training and hardware results
- training_history.png: Training progress plots
- accuracy_comparison.png: Before/after quantization comparison

Crystallization Simulation:
- Pin_*mW.npz: Complete simulation results (includes laser power data)
- checkpoint_Pin*mW.pkl: Checkpoint files for resume
- crystallization_images_Pin*mW/: Time-series images (if enabled)
- power_sweep_*to*mW.npz: Power sweep combined results
- power_sweep_*to*mW_summary_plot.png: Power sweep summary plots
- *_comprehensive.csv: Converted CSV files with all time series data
- *_summary.csv: Power sweep summary CSV files

Data Conversion:
- Pin_*mW_comprehensive.csv: Complete time series data with laser power
- power_sweep_*to*mW_summary.csv: Power sweep summary data

SYSTEM REQUIREMENTS
------------------
- Python 3.7+
- NumPy, SciPy, Matplotlib
- Pillow (PIL) for image processing
- At least 4GB RAM for crystallization simulation
- Optional: Qt5 backend for real-time visualization

PERFORMANCE NOTES
-----------------
- Neural network training: ~5-10 minutes on modern CPU
- Crystallization simulation: 30-60 minutes depending on settings
- Power sweep simulation: 2-4 hours for 3-5 mW range (21 simulations)
- Use "No GUI" mode for batch processing or server environments
- Checkpoint files allow interrupting and resuming long simulations

REFERENCES
----------
The crystallization simulation is based on:
"Laser-induced crystallization of amorphous Ge2Sb2Te5 films"
More information: https://arxiv.org/abs/2107.02035

Please cite this paper if you use the crystallization simulation in your research.

TROUBLESHOOTING
--------------
1. MNIST files not found:
   Download the four .gz files from http://yann.lecun.com/exdb/mnist/

2. Matplotlib display issues:
   Try different backends or use "No GUI" mode

3. Memory issues in simulation:
   Reduce grid size in init_params.py or use checkpoint resume

4. Image prediction issues:
   Ensure images are clear, single digits on contrasting backgrounds
   Check the debug_preprocessed folder for preprocessing results

5. Checkpoint corruption:
   Delete .pkl files and restart simulation

6. Power sweep simulation issues:
   - Ensure sufficient disk space for multiple simulation files
   - Use smaller power ranges for testing (e.g., 3.0-3.2 mW)
   - Check individual simulation results in power sweep output

7. CSV conversion issues:
   - Ensure .npz files are in the same directory as the conversion script
   - Check that files are not corrupted or incomplete
   - Verify that laser power information is embedded in NPZ files

