"""
Laser Model Module
Contains laser parameters, intensity distribution and waveform functions
"""
import numpy as np

class LaserModel:
    def __init__(self, Pin=5e-3):
        """Initialize laser parameters"""
        self.w0 = 0.6e-6  # laser radius = 0.6 um
        self.Pin = Pin  # laser power
        self.pulseWidth = 300e-9  # laser pulse width
        self.edgeWidth = 8e-9  # laser edge width
        self.t_final = 2 * self.pulseWidth  # end time
        #self.t_final = 30
    
    def calculate_intensity(self, X, Y, Lx, Ly):
        """Calculate laser intensity distribution"""
        I = 2 * self.Pin / (np.pi * self.w0**2) * np.exp(-2 * ((X - Lx/2)**2 + (Y - Ly/2)**2) / self.w0**2)
        return I
    
    def waveform(self, t):
        """Laser waveform function
        t: time; p: intensity ratio [0 1] - isosceles trapezoid
        """
        if t < self.edgeWidth:
            return t / self.edgeWidth
        elif t < self.pulseWidth + self.edgeWidth:
            return 1
        elif t < self.pulseWidth + 2 * self.edgeWidth:
            return 1 - (t - self.pulseWidth - self.edgeWidth) / self.edgeWidth
        else:
            return 0
    
    def create_analysis_mask(self, X_GCA, Y_GCA, Lx, Ly):
        """Create analysis region mask (laser FWHM region)"""
        mask = np.zeros_like(X_GCA)
        distance = np.sqrt((Y_GCA - Ly/2)**2 + (X_GCA - Lx/2)**2)
        mask[distance <= np.sqrt(2*np.log(2)) * self.w0/2] = 1  # only the sites within laser FWHM
        return mask