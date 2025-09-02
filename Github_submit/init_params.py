"""
Initialize Parameters Module
Contains initialization of all physical, geometric and simulation parameters
"""
import numpy as np

def initialize_thermal_parameters():
    """Initialize thermodynamic parameters"""
    params = {}
    
    # GST
    params['k_GST_a'] = 0.2  # thermal conductivity of a-GST, W/(mK)
    params['k_GST_c'] = 0.5  # thermal conductivity of c-GST, W/(mK)
    params['Cp_GST'] = 1.25e6  # density X specific heat, J/(m^3 K)
    params['alpha_GST_a'] = params['k_GST_a'] / params['Cp_GST']
    params['alpha_GST_c'] = params['k_GST_c'] / params['Cp_GST']
    
    # SiN
    params['k_SiN'] = 20  # thermal conductivity of SiN, W/(mK)
    params['Cp_SiN'] = 700 * 3100  # density X specific heat, J/(m^3 K)
    params['alpha_SiN'] = params['k_SiN'] / params['Cp_SiN']
    
    return params

def initialize_electrical_parameters():
    """Initialize electrical parameters"""
    params = {}
    params['R_amorphous'] = 1e5  # amorphous resistance, Ohm
    params['R_crystalline'] = 1e2  # crystalline resistance, Ohm
    return params

def initialize_geometry():
    """Initialize geometry parameters and mesh"""
    geom = {}
    
    # Geometry parameters
    geom['Lx'] = 20e-6  # x length
    geom['Ly'] = 20e-6  # y length
    geom['Lz_GST'] = 30e-9  # GST thickness
    geom['Lz_SiN'] = 50e-9  # SiN thickness
    
    # nonuniform meshing
    h = 15e-9  # minimum space step
    
    # Create non-uniform grid
    x_parts = [
        np.arange(0, 6.01, 0.5),
        np.arange(6.2, 8.01, 0.2),
        np.arange(8.1, 8.51, 0.1),
        np.arange(8.55, 9.11, 0.05),
        np.arange(9.13, 10.91, 0.03),
        np.arange(10.95, 11.51, 0.05),
        np.arange(11.6, 12.01, 0.1),
        np.arange(12.2, 14.01, 0.2),
        np.arange(14.5, 20.01, 0.5)
    ]
    geom['x'] = np.concatenate(x_parts) * 1e-6
    geom['y'] = geom['x'].copy()
    geom['z'] = np.array([0, 0.015, 0.03, 0.05, 0.08]) * 1e-6
    
    # space interval
    geom['dx'] = np.diff(geom['x'])
    geom['dx'] = np.append(geom['dx'], geom['dx'][-1])
    geom['dy'] = geom['dx'].copy()
    geom['dz'] = np.diff(geom['z'])
    geom['dz'] = np.append(geom['dz'], geom['dz'][-1])
    
    geom['dX'], geom['dY'], geom['dZ'] = np.meshgrid(geom['dx'], geom['dy'], geom['dz'], indexing='ij')
    geom['X'], geom['Y'] = np.meshgrid(geom['x'], geom['y'], indexing='ij')
    
    # time interval
    FN = 1/6  # Stable condition: Fourier number<=1/6
    thermal_params = initialize_thermal_parameters()
    dt = h**2 * FN / max([thermal_params['alpha_SiN'], thermal_params['alpha_GST_a'], thermal_params['alpha_GST_c']])
    dt = min(dt, 4e-12)
    
    # time rotation strategy
    geom['dt1'] = 2 * (1 + np.sqrt(2)/2) * dt
    geom['dt2'] = 2 * (1 - np.sqrt(2)/2) * dt
    geom['h'] = h
    
    return geom

def initialize_optical_parameters():
    """Initialize optical parameters"""
    optical = {}
    
    optical['wl'] = 660e-9  # center wavelength
    
    # GST
    optical['N_GST_c'] = 4.61 - 4.01j  # complex refractive index of c-GST
    optical['N_GST_a'] = 4.36 - 1.79j  # complex refractive index of a-GST
    optical['epsilon_a'] = optical['N_GST_a']**2  # dielectric constant of a-GST
    optical['epsilon_c'] = optical['N_GST_c']**2  # dielectric constant of c-GST
    
    # SiN
    optical['N_SiN'] = 2.0193 + 0j  # complex refractive index of SiN
    
    return optical

def initialize_gca_parameters():
    """Initialize GCA parameters"""
    gca = {}
    
    # Physical constants
    gca['kB_eV'] = 8.617343e-5  # 1st Boltzmann constant, eV/K 
    gca['kB_J'] = 1.38e-23  # 2nd Boltzmann constant, J/K 
    gca['r_atom'] = 0.1365e-9  # atomic radius
    gca['Rh'] = 0.1365e-9  # hydrodynamic radius
    gca['Ea'] = 2.45  # activation energy, eV 
    gca['sigma'] = 0.06  # interfacial energy,J/m^2 
    gca['vm'] = 2.9e-28  # volume of GST monomer, m^3 
    gca['d_GST'] = 2 * (3 / (4 * np.pi) * gca['vm'])**(1/3)  # diameter of a GST molecule, m
    gca['lambdaj'] = 2.99e-10  # jump distance, m 
    gca['Tm'] = 900  # melting temperature, K 
    gca['DHf'] = 625e6  # entropy of fusion, J/m^3 
    gca['eta_inf'] = 0.012  # viscosity at infinite temperature
    gca['Tg'] = 472  # glass transition temperature, K
    gca['m'] = 140  # fragility
    gca['Tglass'] = 534  # transition temperature between supercooled state and glass state
    gca['theta'] = 130 * np.pi / 180  # wetting angle
    gca['f'] = (2 - 3*np.cos(gca['theta']) + np.cos(gca['theta'])**3) / 4  # wetting factor
    gca['nij'] = 8  # number of neighbors in square lattice
    
    # GCA grid parameters
    gca['N'] = 400
    gca['D'] = 6 * gca['d_GST']  # space interval
    gca['h_GCA'] = gca['D']
    
    return gca

def initialize_gca_grid(Lx, Ly, gca_params):
    """Initialize GCA calculation grid"""
    N = gca_params['N']
    h_GCA = gca_params['h_GCA']
    
    x_GCA_min = Lx/2 - N * h_GCA / 2
    x_GCA_max = Lx/2 + N * h_GCA / 2
    x_GCA = np.arange(x_GCA_min, x_GCA_max, h_GCA)
    y_GCA = x_GCA.copy()
    X_GCA, Y_GCA = np.meshgrid(x_GCA, y_GCA, indexing='ij')
    
    return x_GCA, y_GCA, X_GCA, Y_GCA

def initialize_temperature(x, y, z, T0=298.15):
    """Initialize temperature field"""
    T = T0 * np.ones((len(x), len(y), len(z)))  # temperature array
    Temp = T.copy()
    return T, Temp

def initialize_save_arrays(t_final, T0):
    """Initialize arrays for saving data"""
    t_save = 1e-10  # time interval to save data
    Num_save = int(np.ceil(t_final / t_save)) + 1  # total length of saved data
    
    arrays = {
        't_heat': np.full(Num_save, np.nan),
        'Tmax_heat': np.full(Num_save, np.nan),
        'Xf_save': np.full(Num_save, np.nan),
        't_Xf': np.full(Num_save, np.nan),
        'Reflectivity': np.full(Num_save, np.nan),
        'Transmissivity': np.full(Num_save, np.nan)
    }
    
    arrays['t_heat'][0] = 0
    arrays['Tmax_heat'][0] = T0
    
    return arrays, Num_save

def calculate_resistance(Xf, R_amorphous=1e5, R_crystalline=1e2):
    """
    Calculate total resistance using parallel resistance model
    Based on MATLAB formula: R_total = (Ra * Rc) / ((1 - Xf) * Rc + Xf * Ra)
    
    Parameters:
    -----------
    Xf : float
        Crystallization fraction (0 to 1)
    R_amorphous : float
        Amorphous base resistance (default 1e5 Ohm)
    R_crystalline : float
        Crystalline base resistance (default 1e2 Ohm)
    
    Returns:
    --------
    R_total : float
        Total resistance in Ohms
    """
    # Ensure Xf is in valid range
    Xf = np.clip(Xf, 0, 1)
    
    # Parallel resistance formula from MATLAB code
    R_total = (R_amorphous * R_crystalline) / ((1 - Xf) * R_crystalline + Xf * R_amorphous)
    
    return R_total