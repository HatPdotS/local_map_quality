#!/das/work/p17/p17490/CONDA/processing_crystfel_tools/bin/python
#SBATCH -c 20
#SBATCH -o test_data/test_comp_map.out

import numpy as np
from src import Compare
from time import time



# Now we can import from the package
from src.compare import Compare

absolutely_tol = 0.01


test_map1 = 'test_data/noisy_map1.ccp4'
test_map2 = 'test_data/noisy_map2.ccp4'

comp = Compare(test_map1, test_map2)
t = time()
corr_map_direct = comp.compare_real_space(r=3)
print("Direct method time:", time() - t)
t = time()
corr_map_FT = comp.compare_FT(r=3)
print("FFT method time:", time() - t)

comp.write_corr_map('test_data/corr_map_FT.ccp4')

assert np.allclose(corr_map_direct, corr_map_FT,atol=absolutely_tol), "Correlation maps from direct and FT methods do not match!"
print(f"Test passed: Correlation maps from direct and FT methods match within tolerance of {absolutely_tol}.")