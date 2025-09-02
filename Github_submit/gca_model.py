"""
GCA (Grain Crystallization Algorithm) Model Module
Contains crystallization kinetics calculations
"""
import numpy as np
from scipy.interpolate import RegularGridInterpolator

class GCAModel:
    def __init__(self, gca_params, N):
        """Initialize GCA model"""
        self.params = gca_params
        self.N = N
        self.nij = gca_params['nij']
        
        # Initialize state arrays
        self.r = np.zeros((N, N))  # rij of as-deposited amorphous state
        self.phi = np.pi * np.random.rand(N, N)  # random distribution of phi_ij
        self.N_am = self.nij * np.ones((N, N))  # number of amorphous neighbors
        self.N_cr = np.zeros((N, N))  # number of crystalline neighbors
        self.N_phi = np.zeros((N, N))  # number of crystalline neighbors belongs to same grain
        
        # Rate coefficients
        self.Cnu = np.zeros((N, N))
        self.Cgr = np.zeros((N, N))
        self.Cdi = np.zeros((N, N))
        
        # Time tracking
        self.t_total_GCA = 0
        
    def n_am(self, i, j):
        """number of amorphous neighbors, n_am"""
        # periodic boundary condition - exactly as MATLAB
        ii = [(i-1) % self.N, i % self.N, (i+1) % self.N]
        jj = [(j-1) % self.N, j % self.N, (j+1) % self.N]
        neighbors = self.r[np.ix_(ii, jj)]
        y = self.nij - np.sum(neighbors) + self.r[i, j]
        self.N_am[i, j] = y
        return y
    
    def n_phi(self, i, j):
        """number of crystalline neighbors at orientation phi (for dissociation)"""
        # periodic boundary condition - exactly as MATLAB
        ii = [(i-1) % self.N, i % self.N, (i+1) % self.N]
        jj = [(j-1) % self.N, j % self.N, (j+1) % self.N]
        phi_neighbors = self.phi[np.ix_(ii, jj)]
        y = np.sum(phi_neighbors == phi_neighbors[1, 1]) - 1
        self.N_phi[i, j] = y
        return y
    
    def n_gr(self, i, j):
        """number of all crystalline neighbors (for growth)"""
        # periodic boundary condition - exactly as MATLAB
        ii = [(i-1) % self.N, i % self.N, (i+1) % self.N]
        jj = [(j-1) % self.N, j % self.N, (j+1) % self.N]
        neighbors = self.r[np.ix_(ii, jj)]
        y = np.sum(neighbors) - self.r[i, j]
        self.N_cr[i, j] = y
        return y
    
    def grow(self, i, j):
        """determine which grain the site will be grow onto"""
        # check the number of crystalline neighbors and randomly grow onto one neighbors
        n_cr = self.n_gr(i, j)
        if n_cr == 0:
            return i, j
        loc = int(np.ceil(n_cr * np.random.rand()))
        s1 = 0
        ii = [(i-1) % self.N, i % self.N, (i+1) % self.N]
        jj = [(j-1) % self.N, j % self.N, (j+1) % self.N]
        for k in ii:
            for l in jj:
                if k == i and l == j:
                    continue
                if self.r[k, l] == 1:
                    s1 += 1
                    if s1 == loc:
                        return k, l
        return i, j  # fallback
    
    def updateC(self, i, j, Pnu, Pgr, Pdi):
        """update rates Cnu, Cgr, Cdi of one site and its neighbors"""
        ii = [(i-1) % self.N, i % self.N, (i+1) % self.N]
        jj = [(j-1) % self.N, j % self.N, (j+1) % self.N]
        for row in ii:
            for col in jj:
                n_am_val = self.n_am(row, col)
                n_gr_val = self.n_gr(row, col)
                n_phi_val = self.n_phi(row, col)
                if self.r[row, col] == 0:
                    self.Cnu[row, col] = n_am_val * Pnu[row, col]
                    if n_gr_val == 0:
                        self.Cgr[row, col] = 0
                    else:
                        self.Cgr[row, col] = n_gr_val * Pgr[row, col]
                    self.Cdi[row, col] = 0
                else:
                    self.Cnu[row, col] = 0
                    self.Cgr[row, col] = 0
                    self.Cdi[row, col] = (self.nij - n_phi_val) * Pdi[row, col]
    
    def calculate_probabilities(self, T_GCA):
        """Calculate GCA probabilities"""
        kB_eV = self.params['kB_eV']
        kB_J = self.params['kB_J']
        r_atom = self.params['r_atom']
        Rh = self.params['Rh']
        Ea = self.params['Ea']
        sigma = self.params['sigma']
        vm = self.params['vm']
        d_GST = self.params['d_GST']
        lambdaj = self.params['lambdaj']
        Tm = self.params['Tm']
        DHf = self.params['DHf']
        eta_inf = self.params['eta_inf']
        Tg = self.params['Tg']
        m = self.params['m']
        Tglass = self.params['Tglass']
        f = self.params['f']
        D = self.params['D']
        
        # piecewise viscosity (exactly as in MATLAB)
        tmp = (np.log10(eta_inf) + (12 - np.log10(eta_inf)) * Tg / Tglass * 
               np.exp((m / (12 - np.log10(eta_inf)) - 1) * (Tg / Tglass - 1)))
        eta_Tglass = 10**tmp
        eta0 = eta_Tglass * np.exp(-Ea / kB_eV / Tglass)
        
        eta1 = eta0 * np.exp(Ea / kB_eV / T_GCA)  # T < Tglass
        tmp = (np.log10(eta_inf) + (12 - np.log10(eta_inf)) * Tg / T_GCA * 
               np.exp((m / (12 - np.log10(eta_inf)) - 1) * (Tg / T_GCA - 1)))
        eta2 = 10**tmp  # T >= Tglass
        eta1[T_GCA >= Tglass] = 0
        eta2[T_GCA < Tglass] = 0
        eta = eta1 + eta2  # for all T
        
        # nucleation (exactly as in MATLAB)
        Dg = vm * DHf * (Tm - T_GCA) / Tm * 2 * T_GCA / (Tm + T_GCA)  # bulk Gibbs energy difference
        nc = f * 32 * np.pi / 3 * vm**2 * sigma**3 / Dg**3  # critical number
        DGc = f * 16 * np.pi / 3 * vm**2 * sigma**3 / Dg**2  # critical energy barrier
        gamma = kB_J * T_GCA / (3 * np.pi * lambdaj**3) / eta  # jump frequency
        Z = np.sqrt(Dg / (6 * np.pi * kB_J * T_GCA * nc))  # Zeldovich factor
        
        # Probabilities (exactly as in MATLAB)
        Pgr = 4 * r_atom * kB_J * T_GCA / (3 * np.pi * Rh * lambdaj**2 * D) / eta * 1  # growth
        Pdi = 4 * r_atom * kB_J * T_GCA / (3 * np.pi * Rh * lambdaj**2 * D) / eta * np.exp(-Dg / (kB_J * T_GCA))  # dissociation
        Pnu = 4 * gamma * nc**(2/3) * Z * np.exp(-DGc / (kB_J * T_GCA)) * nc * (D / d_GST)**2  # nucleation
        Pnu[T_GCA >= Tm] = 0  # nucleation probability = 0 for T>=Tm
        
        return Pnu, Pgr, Pdi
    
    def run_gca_step(self, t_total_heat, T_GCA, Pnu, Pgr, Pdi):
        """Run GCA algorithm up to specified time"""
        while True:
            # step 3 compute total probabilities
            a0 = np.sum(self.Cnu) + np.sum(self.Cgr) + np.sum(self.Cdi)  # sum of all rates
            
            if a0 == 0:
                break
                
            # step 4 determine the increment time
            n1 = np.random.rand()
            n2 = np.random.rand()  # two random numbers
            dtau = (1/a0) * np.log(1/n1)  # GCA time step
            self.t_total_GCA += dtau
            if self.t_total_GCA > t_total_heat:  # if GCA time > heat time, quit
                self.t_total_GCA -= dtau
                break
            
            # step 5 identify the event and site (i,j)
            s = 0  # sum
            a = 0  # which operation
            found = False
            for ii in range(self.N):
                for jj in range(self.N):
                    s += self.Cnu[ii, jj]
                    if s >= n2 * a0:  # if nucleation
                        a = 1
                        found = True
                        break
                    s += self.Cgr[ii, jj]
                    if s >= n2 * a0:  # if growth
                        a = 2
                        found = True
                        break
                    s += self.Cdi[ii, jj]
                    if s >= n2 * a0:  # if dissociation
                        a = 3
                        found = True
                        break
                if found:
                    break
            
            # step 6 update r & phi
            if a == 1:  # nucleation
                self.r[ii, jj] = 1
            elif a == 2:  # growth
                kk, ll = self.grow(ii, jj)
                self.r[ii, jj] = 1
                self.phi[ii, jj] = self.phi[kk, ll]
            elif a == 3:  # dissociation
                self.r[ii, jj] = 0
                self.phi[ii, jj] = np.pi * np.random.rand()
            
            # step 7 update Cnu, Cgr, Cdi
            # only update those sites that have changed and their neighbors
            self.updateC(ii, jj, Pnu, Pgr, Pdi)
            
            # step 8 return to step 3
    
    def calculate_crystallized_fraction(self, mask):
        """Calculate crystallized fraction"""
        N_mask = np.sum(mask)
        Xf = np.sum(self.r * mask) / N_mask
        return Xf