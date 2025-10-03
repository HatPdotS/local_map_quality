import gemmi
import numpy as np

map1 = '/das/work/p17/p17490/Peter/Library/local_map_quality/test_data/Mask_BM.ccp4'


def add_noise_to_map(input_map_path, output_map_path, noise_level=0.1):
    """
    Add Gaussian noise to a map and save the noisy map.
    
    Args:
        input_map_path (str): Path to the input map file
    
    """

    mapin = gemmi.read_ccp4_map(input_map_path)
    mapin.setup(0.0)
    array = np.array(mapin.grid)
    noise = np.random.normal(0, noise_level, array.shape)
    noisy_array = array + noise
    mapin.grid = gemmi.FloatGrid(noisy_array.astype(np.float32), mapin.grid.unit_cell, mapin.grid.spacegroup)
    mapin.write_ccp4_map(output_map_path)

add_noise_to_map(map1, 'test_data/noisy_map1.ccp4', noise_level=0.1)
add_noise_to_map(map1, 'test_data/noisy_map2.ccp4', noise_level=0.2)