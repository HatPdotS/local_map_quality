import gemmi
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import signal, fft

class Compare:
    def __init__(self, path1, path2):
        self.path1 = path1
        self.path2 = path2
        self.maps1 = gemmi.read_ccp4_map(self.path1)
        self.maps1.setup(0.0)
        self.maps2 = gemmi.read_ccp4_map(self.path2)
        self.maps2.setup(0.0)
        assert self.maps1.grid.shape == self.maps2.grid.shape, "Maps have different grids"
        self.array1 = np.array(self.maps1.grid)
        self.array2 = np.array(self.maps2.grid)

    def compare_real_space(self, r=3):
        """
        Calculate correlation between corresponding boxes of radius r for each voxel.
        Fully vectorized implementation using sliding windows.
        
        Args:
            r (int): Radius of the box around each voxel
            
        Returns:
            np.ndarray: Correlation map of same shape as input maps
        """
        # Window size is 2*r + 1 in each dimension
        window_size = 2 * r + 1
        
        # Pad the arrays with periodic boundary conditions (wrap around)
        pad_width = r
        array1_padded = np.pad(self.array1, pad_width, mode='wrap')
        array2_padded = np.pad(self.array2, pad_width, mode='wrap')
        
        # Create sliding windows for both arrays
        # This creates views of shape (N, M, K, window_size, window_size, window_size)
        windows1 = sliding_window_view(array1_padded, (window_size, window_size, window_size))
        windows2 = sliding_window_view(array2_padded, (window_size, window_size, window_size))
        
        # Reshape to (N*M*K, window_size^3) for vectorized correlation calculation
        N, M, K = self.array1.shape
        num_voxels = N * M * K
        box_size = window_size ** 3
        
        # Flatten the spatial dimensions but keep the window dimensions
        windows1_flat = windows1.reshape(num_voxels, box_size)
        windows2_flat = windows2.reshape(num_voxels, box_size)
        
        # Calculate means for each window
        mean1 = np.mean(windows1_flat, axis=1, keepdims=True)
        mean2 = np.mean(windows2_flat, axis=1, keepdims=True)
        
        # Center the data
        centered1 = windows1_flat - mean1
        centered2 = windows2_flat - mean2
        
        # Calculate standard deviations
        std1 = np.sqrt(np.mean(centered1**2, axis=1))
        std2 = np.sqrt(np.mean(centered2**2, axis=1))
        
        # Calculate covariance
        covariance = np.mean(centered1 * centered2, axis=1)
        
        # Calculate correlation coefficient
        # Handle division by zero (when std is 0)
        denominator = std1 * std2
        correlation = np.where(denominator > 0, covariance / denominator, 0.0)
        
        # Reshape back to original shape
        correlation_map = correlation.reshape(N, M, K)

        self.correlation_map = correlation_map

        return self.correlation_map
    
    def compare_FT(self, r=3):
        """
        Calculate correlation between corresponding boxes of radius r for each voxel.
        Uses FFT-based convolution for much faster computation.
        
        This method computes local correlation using the formula:
        corr(i) = sum((X - mean(X)) * (Y - mean(Y))) / (std(X) * std(Y) * N)
        
        Using convolutions in Fourier space:
        - sum(X*Y) can be computed as convolution
        - sum(X), sum(Y), sum(X^2), sum(Y^2) can be computed as convolutions with a box kernel
        
        Args:
            r (int): Radius of the box around each voxel
            
        Returns:
            np.ndarray: Correlation map of same shape as input maps
        """
        # Window size is 2*r + 1 in each dimension
        window_size = 2 * r + 1
        
        # Create a box kernel (uniform weights)
        kernel = np.ones((window_size, window_size, window_size))
        n = kernel.sum()  # Number of elements in the box
        
        # Compute local sums using FFT convolution (with periodic boundary conditions)
        # Using 'same' mode with periodic wrapping
        sum1 = fft.fftn(self.array1) * fft.fftn(kernel, s=self.array1.shape)
        sum1 = np.real(fft.ifftn(sum1))
        
        sum2 = fft.fftn(self.array2) * fft.fftn(kernel, s=self.array2.shape)
        sum2 = np.real(fft.ifftn(sum2))
        
        # Compute local sums of squares
        sum1_sq = fft.fftn(self.array1**2) * fft.fftn(kernel, s=self.array1.shape)
        sum1_sq = np.real(fft.ifftn(sum1_sq))
        
        sum2_sq = fft.fftn(self.array2**2) * fft.fftn(kernel, s=self.array2.shape)
        sum2_sq = np.real(fft.ifftn(sum2_sq))
        
        # Compute local sum of products
        sum12 = fft.fftn(self.array1 * self.array2) * fft.fftn(kernel, s=self.array1.shape)
        sum12 = np.real(fft.ifftn(sum12))
        
        # Compute local means
        mean1 = sum1 / n
        mean2 = sum2 / n
        
        # Compute local standard deviations
        # var(X) = E[X^2] - E[X]^2
        var1 = (sum1_sq / n) - mean1**2
        var2 = (sum2_sq / n) - mean2**2
        
        # Ensure non-negative variances (numerical errors can cause small negative values)
        var1 = np.maximum(var1, 0)
        var2 = np.maximum(var2, 0)
        
        std1 = np.sqrt(var1)
        std2 = np.sqrt(var2)
        
        # Compute covariance
        # cov(X,Y) = E[XY] - E[X]E[Y]
        covariance = (sum12 / n) - (mean1 * mean2)
        
        # Compute correlation coefficient
        denominator = std1 * std2
        correlation_map = np.where(denominator > 1e-10, covariance / denominator, 0.0)
        
        # Clip to valid correlation range [-1, 1] (numerical errors can cause slight violations)
        correlation_map = np.clip(correlation_map, -1.0, 1.0)
        
        # Roll the map by radius in all directions to center the kernel
        correlation_map = np.roll(correlation_map, shift=(-r,-r,-r), axis=(0,1,2))
        
        self.correlation_map = correlation_map
        
        return self.correlation_map

    def write_corr_map(self,path):
        """Write the correlation map to a CCP4 file."""
        if not hasattr(self, 'correlation_map'):
            raise ValueError("Correlation map not computed yet. Call compare() first.")
        array = self.correlation_map.astype(np.float32)

        map_ccp = gemmi.Ccp4Map()
        map_ccp.grid = gemmi.FloatGrid(array, self.maps1.grid.unit_cell, gemmi.SpaceGroup('P 1'))
        
        mean_val = np.mean(array)
        map_ccp.setup(float(mean_val))
        map_ccp.update_ccp4_header()

        map_ccp.write_ccp4_map(path)