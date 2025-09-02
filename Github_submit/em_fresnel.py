"""
Electromagnetic Calculation Module
Contains Effective Medium Theory and Fresnel Equations
"""
import numpy as np

class EMFresnel:
    def __init__(self, optical_params, Lz_GST, Lz_SiN):
        """Initialize electromagnetic calculations"""
        self.optical = optical_params
        self.Lz_GST = Lz_GST
        self.Lz_SiN = Lz_SiN
        
        # Pre-calculate SiN matrix
        self.calculate_sin_matrix()
    
    def calculate_sin_matrix(self):
        """Pre-calculate transfer matrix for SiN layer"""
        wl = self.optical['wl']
        N_SiN = self.optical['N_SiN']
        
        psi_SiN = 2 * np.pi / wl * N_SiN * self.Lz_SiN
        self.M_SiN = np.array([[np.cos(psi_SiN), (1j/N_SiN) * np.sin(psi_SiN)],
                              [1j * N_SiN * np.sin(psi_SiN), np.cos(psi_SiN)]])
    
    def effective_medium_theory(self, Xf):
        """Effective Medium Theory calculation"""
        epsilon_a = self.optical['epsilon_a']
        epsilon_c = self.optical['epsilon_c']
        
        # Effective Medium Theory
        right = Xf * (epsilon_c - 1) / (epsilon_c + 2) + (1 - Xf) * (epsilon_a - 1) / (epsilon_a + 2)
        epsilon_eff = (1 + 2 * right) / (1 - right)
        N_eff = np.sqrt(epsilon_eff)
        n_eff = np.real(N_eff)
        k_eff = -np.imag(N_eff)
        alpha_eff = 4 * np.pi * k_eff / self.optical['wl']  # new absorption coefficient
        
        return N_eff, n_eff, k_eff, alpha_eff
    
    def fresnel_equations(self, N_eff):
        """Fresnel equations for calculating reflectivity and transmissivity"""
        wl = self.optical['wl']
        
        # Fresnel Equations
        # incident angle = 0
        psi_GST = 2 * np.pi / wl * N_eff * self.Lz_GST
        M_GST = np.array([[np.cos(psi_GST), (1j/N_eff) * np.sin(psi_GST)],
                         [1j * N_eff * np.sin(psi_GST), np.cos(psi_GST)]])
        
        M = M_GST @ self.M_SiN
        m11, m12, m21, m22 = M[0,0], M[0,1], M[1,0], M[1,1]
        
        refl = (m11 - m22 + m12 - m21) / (m11 + m22 + m12 + m21)
        trans = 2 / (m11 + m22 + m12 + m21)
        
        Refl = abs(refl)**2
        Trans = abs(trans)**2
        
        return Refl, Trans
    
    def calculate_optical_properties(self, Xf):
        """Calculate complete optical properties"""
        N_eff, n_eff, k_eff, alpha_eff = self.effective_medium_theory(Xf)
        Refl, Trans = self.fresnel_equations(N_eff)
        
        return {
            'N_eff': N_eff,
            'n_eff': n_eff,
            'k_eff': k_eff,
            'alpha_eff': alpha_eff,
            'Reflectivity': Refl,
            'Transmissivity': Trans
        }