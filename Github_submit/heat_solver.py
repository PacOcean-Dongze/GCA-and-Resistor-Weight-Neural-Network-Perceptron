"""
Heat Solver Module
Contains numerical solution of heat conduction equations
"""
import numpy as np

class HeatSolver:
    def __init__(self, thermal_params, geom, optical_params):
        """Initialize heat solver"""
        self.thermal = thermal_params
        self.geom = geom
        self.optical = optical_params
        
    def solve_heat_step(self, T, Q, dt_current, alpha_eff):
        """Solve heat conduction equation for one time step"""
        Temp = T.copy()
        
        x = self.geom['x']
        y = self.geom['y']
        z = self.geom['z']
        dX = self.geom['dX']
        dY = self.geom['dY']
        dZ = self.geom['dZ']
        Lz_GST = self.geom['Lz_GST']
        h = self.geom['h']
        
        k_GST_a = self.thermal['k_GST_a']
        k_SiN = self.thermal['k_SiN']
        Cp_GST = self.thermal['Cp_GST']
        alpha_GST_a = self.thermal['alpha_GST_a']
        alpha_SiN = self.thermal['alpha_SiN']
        
        i_slice = slice(1, len(x)-1)
        j_slice = slice(1, len(y)-1)
        
        # GST top layer
        k = 0
        Temp[i_slice, j_slice, k] = (
            T[i_slice, j_slice, k] + 
            alpha_GST_a * dt_current * 2 * (
                (dX[slice(i_slice.start-1, i_slice.stop-1), j_slice, k] * 
                (T[slice(i_slice.start+1, i_slice.stop+1), j_slice, k] - T[i_slice, j_slice, k]) -
                dX[i_slice, j_slice, k] * 
                (T[i_slice, j_slice, k] - T[slice(i_slice.start-1, i_slice.stop-1), j_slice, k])) /
                (dX[i_slice, j_slice, k] * dX[slice(i_slice.start-1, i_slice.stop-1), j_slice, k]) /
                (dX[i_slice, j_slice, k] + dX[slice(i_slice.start-1, i_slice.stop-1), j_slice, k]) +
            
                (dY[i_slice, slice(j_slice.start-1, j_slice.stop-1), k] * 
                (T[i_slice, slice(j_slice.start+1, j_slice.stop+1), k] - T[i_slice, j_slice, k]) -
                dY[i_slice, j_slice, k] * 
                (T[i_slice, j_slice, k] - T[i_slice, slice(j_slice.start-1, j_slice.stop-1), k])) /
                (dY[i_slice, j_slice, k] * dY[i_slice, slice(j_slice.start-1, j_slice.stop-1), k]) /
                (dY[i_slice, j_slice, k] + dY[i_slice, slice(j_slice.start-1, j_slice.stop-1), k]) +
            
                (dZ[i_slice, j_slice, k] * (T[i_slice, j_slice, k+1] - T[i_slice, j_slice, k]) -
                dZ[i_slice, j_slice, k] * (T[i_slice, j_slice, k] - T[i_slice, j_slice, k+1])) /
                (dZ[i_slice, j_slice, k] * dZ[i_slice, j_slice, k]) /
                (dZ[i_slice, j_slice, k] + dZ[i_slice, j_slice, k])
            ) + 
            dt_current / Cp_GST * Q[i_slice, j_slice] * 2 / h * 
            (np.exp(-alpha_eff * z[k]) - np.exp(-alpha_eff * (z[k] + h/2)))
        )
    
        # GST inner layer
        for k in range(1, np.where(z >= Lz_GST)[0][0]):
            Temp[i_slice, j_slice, k] = (
                T[i_slice, j_slice, k] + 
                alpha_GST_a * dt_current * 2 * (
                    (dX[slice(i_slice.start-1, i_slice.stop-1), j_slice, k] * 
                    (T[slice(i_slice.start+1, i_slice.stop+1), j_slice, k] - T[i_slice, j_slice, k]) -
                    dX[i_slice, j_slice, k] * 
                    (T[i_slice, j_slice, k] - T[slice(i_slice.start-1, i_slice.stop-1), j_slice, k])) /
                    (dX[i_slice, j_slice, k] * dX[slice(i_slice.start-1, i_slice.stop-1), j_slice, k]) /
                    (dX[i_slice, j_slice, k] + dX[slice(i_slice.start-1, i_slice.stop-1), j_slice, k]) +
                
                    (dY[i_slice, slice(j_slice.start-1, j_slice.stop-1), k] * 
                    (T[i_slice, slice(j_slice.start+1, j_slice.stop+1), k] - T[i_slice, j_slice, k]) -
                    dY[i_slice, j_slice, k] * 
                    (T[i_slice, j_slice, k] - T[i_slice, slice(j_slice.start-1, j_slice.stop-1), k])) /
                    (dY[i_slice, j_slice, k] * dY[i_slice, slice(j_slice.start-1, j_slice.stop-1), k]) /
                    (dY[i_slice, j_slice, k] + dY[i_slice, slice(j_slice.start-1, j_slice.stop-1), k]) +
                
                    (dZ[i_slice, j_slice, k-1] * (T[i_slice, j_slice, k+1] - T[i_slice, j_slice, k]) -
                    dZ[i_slice, j_slice, k] * (T[i_slice, j_slice, k] - T[i_slice, j_slice, k-1])) /
                    (dZ[i_slice, j_slice, k] * dZ[i_slice, j_slice, k-1]) /
                    (dZ[i_slice, j_slice, k] + dZ[i_slice, j_slice, k-1])
                ) + 
                dt_current / Cp_GST * Q[i_slice, j_slice] / h * 
                (np.exp(-alpha_eff * (z[k] - h/2)) - np.exp(-alpha_eff * (z[k] + h/2)))
            )
    
        # interface between SiN and GST
        k = np.where(z >= Lz_GST)[0][0]
        dz = self.geom['dz']
        Temp[i_slice, j_slice, k] = (
            (k_SiN * dZ[i_slice, j_slice, k-1] * T[i_slice, j_slice, k+1] + 
            k_GST_a * dZ[i_slice, j_slice, k] * T[i_slice, j_slice, k-1]) /
            (dZ[i_slice, j_slice, k] * k_GST_a + dZ[i_slice, j_slice, k-1] * k_SiN) + 
            dt_current / Cp_GST * Q[i_slice, j_slice] * 2 / (dz[k] + dz[k-1]) *
            (np.exp(-alpha_eff * (z[k] - h/2)) - np.exp(-alpha_eff * z[k]))
        )
    
        # SiN inner layer
        for k in range(np.where(z >= Lz_GST)[0][0] + 1, len(z) - 1):
            Temp[i_slice, j_slice, k] = (
                T[i_slice, j_slice, k] + 
                alpha_SiN * dt_current * 2 * (
                    (dX[slice(i_slice.start-1, i_slice.stop-1), j_slice, k] * 
                    (T[slice(i_slice.start+1, i_slice.stop+1), j_slice, k] - T[i_slice, j_slice, k]) -
                    dX[i_slice, j_slice, k] * 
                    (T[i_slice, j_slice, k] - T[slice(i_slice.start-1, i_slice.stop-1), j_slice, k])) /
                    (dX[i_slice, j_slice, k] * dX[slice(i_slice.start-1, i_slice.stop-1), j_slice, k]) /
                    (dX[i_slice, j_slice, k] + dX[slice(i_slice.start-1, i_slice.stop-1), j_slice, k]) +
                
                    (dY[i_slice, slice(j_slice.start-1, j_slice.stop-1), k] * 
                    (T[i_slice, slice(j_slice.start+1, j_slice.stop+1), k] - T[i_slice, j_slice, k]) -
                    dY[i_slice, j_slice, k] * 
                    (T[i_slice, j_slice, k] - T[i_slice, slice(j_slice.start-1, j_slice.stop-1), k])) /
                    (dY[i_slice, j_slice, k] * dY[i_slice, slice(j_slice.start-1, j_slice.stop-1), k]) /
                    (dY[i_slice, j_slice, k] + dY[i_slice, slice(j_slice.start-1, j_slice.stop-1), k]) +
                
                    (dZ[i_slice, j_slice, k-1] * (T[i_slice, j_slice, k+1] - T[i_slice, j_slice, k]) -
                    dZ[i_slice, j_slice, k] * (T[i_slice, j_slice, k] - T[i_slice, j_slice, k-1])) /
                    (dZ[i_slice, j_slice, k] * dZ[i_slice, j_slice, k-1]) /
                    (dZ[i_slice, j_slice, k] + dZ[i_slice, j_slice, k-1])
                )
            )
    
        # SiN bottom layer
        k = len(z) - 1
        Temp[i_slice, j_slice, k] = (
            T[i_slice, j_slice, k] + 
            alpha_SiN * dt_current * 2 * (
                (dX[slice(i_slice.start-1, i_slice.stop-1), j_slice, k] * 
                (T[slice(i_slice.start+1, i_slice.stop+1), j_slice, k] - T[i_slice, j_slice, k]) -
                dX[i_slice, j_slice, k] * 
                (T[i_slice, j_slice, k] - T[slice(i_slice.start-1, i_slice.stop-1), j_slice, k])) /
                (dX[i_slice, j_slice, k] * dX[slice(i_slice.start-1, i_slice.stop-1), j_slice, k]) /
                (dX[i_slice, j_slice, k] + dX[slice(i_slice.start-1, i_slice.stop-1), j_slice, k]) +
            
                (dY[i_slice, slice(j_slice.start-1, j_slice.stop-1), k] * 
                (T[i_slice, slice(j_slice.start+1, j_slice.stop+1), k] - T[i_slice, j_slice, k]) -
                dY[i_slice, j_slice, k] * 
                (T[i_slice, j_slice, k] - T[i_slice, slice(j_slice.start-1, j_slice.stop-1), k])) /
                (dY[i_slice, j_slice, k] * dY[i_slice, slice(j_slice.start-1, j_slice.stop-1), k]) /
                (dY[i_slice, j_slice, k] + dY[i_slice, slice(j_slice.start-1, j_slice.stop-1), k]) +
            
                (dZ[i_slice, j_slice, k-1] * (T[i_slice, j_slice, k-1] - T[i_slice, j_slice, k]) -
                dZ[i_slice, j_slice, k] * (T[i_slice, j_slice, k] - T[i_slice, j_slice, k-1])) /
                (dZ[i_slice, j_slice, k-1] * dZ[i_slice, j_slice, k]) /
                (dZ[i_slice, j_slice, k-1] + dZ[i_slice, j_slice, k])
            )
        )
        
        return Temp