# Local Map Quality

A Python package for local map quality assessment using correlation analysis between corresponding regions in 3D maps.

## Features

- Efficient vectorized correlation calculation using NumPy stride tricks
- Periodic boundary conditions for crystallographic maps
- Support for CCP4 map format via GEMMI

## Installation

```bash
pip install -e .
```

## Commandline usage

compare_half_maps -h # should get you started

## API

```python
from src.compare import Compare

# Load two maps for comparison
comp = Compare('map1.ccp4', 'map2.ccp4')

# Calculate correlation map with radius 3
correlation_map = comp.compare(r=3)

# Write correlation map to file
comp.write_corr_map('correlation_output.ccp4')
```

## Requirements

- Python >= 3.8
- NumPy
- GEMMI
