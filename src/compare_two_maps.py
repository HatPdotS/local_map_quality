#!/usr/bin/env python3
"""
Command-line script to compare two CCP4 map files and generate a local correlation map.

Usage:
    python compare_two_maps.py map1.ccp4 map2.ccp4 output.ccp4 [--radius 3] [--method fft]
"""

import argparse
import sys
import os

from src.compare import Compare


def main():
    """Main function for command-line interface."""
    parser = argparse.ArgumentParser(
        description='Compare two CCP4 map files and generate a local correlation map.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Compare two maps with default settings (FFT method, radius=3)
  python compare_two_maps.py map1.ccp4 map2.ccp4 correlation.ccp4
  
  # Use a larger radius
  python compare_two_maps.py map1.ccp4 map2.ccp4 correlation.ccp4 --radius 5
  
  # Use real-space method (slower but more direct)
  python compare_two_maps.py map1.ccp4 map2.ccp4 correlation.ccp4 --method real
        """
    )
    
    parser.add_argument('map1', type=str,
                        help='Path to the first CCP4 map file')
    parser.add_argument('map2', type=str,
                        help='Path to the second CCP4 map file')
    parser.add_argument('output', type=str,
                        help='Path for the output correlation map (CCP4 format)')
    parser.add_argument('-r', '--radius', type=int, default=3,
                        help='Radius of the local correlation window (default: 3)')
    parser.add_argument('-m', '--method', type=str, default='fft',
                        choices=['fft', 'real'],
                        help='Comparison method: "fft" (fast, FFT-based) or "real" (slower, real-space) (default: fft)')
    parser.add_argument('-v', '--verbose', action='store_true',
                        help='Print verbose output')
    
    args = parser.parse_args()
    
    # Validate input files exist
    if not os.path.exists(args.map1):
        print(f"Error: Input file '{args.map1}' does not exist.", file=sys.stderr)
        sys.exit(1)
    
    if not os.path.exists(args.map2):
        print(f"Error: Input file '{args.map2}' does not exist.", file=sys.stderr)
        sys.exit(1)
    
    # Validate radius
    if args.radius < 1:
        print(f"Error: Radius must be at least 1 (got {args.radius}).", file=sys.stderr)
        sys.exit(1)
    
    # Create output directory if it doesn't exist
    output_dir = os.path.dirname(args.output)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
        if args.verbose:
            print(f"Created output directory: {output_dir}")
    
    try:
        if args.verbose:
            print(f"Loading maps...")
            print(f"  Map 1: {args.map1}")
            print(f"  Map 2: {args.map2}")
        
        # Initialize comparison object
        comp = Compare(args.map1, args.map2)
        
        if args.verbose:
            print(f"Map shape: {comp.array1.shape}")
            print(f"Computing local correlations (radius={args.radius}, method={args.method})...")
        
        # Compute correlation map
        if args.method == 'fft':
            corr_map = comp.compare_FT(r=args.radius)
        else:
            corr_map = comp.compare_real_space(r=args.radius)
        
        if args.verbose:
            print(f"Correlation statistics:")
            print(f"  Mean: {corr_map.mean():.4f}")
            print(f"  Std:  {corr_map.std():.4f}")
            print(f"  Min:  {corr_map.min():.4f}")
            print(f"  Max:  {corr_map.max():.4f}")
        
        # Write output
        if args.verbose:
            print(f"Writing correlation map to: {args.output}")
        
        comp.write_corr_map(args.output)
        
        if args.verbose:
            print("Done!")
        else:
            print(f"Correlation map written to: {args.output}")
        
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
