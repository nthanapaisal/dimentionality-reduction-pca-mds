#!/usr/bin/env python3
import sys
import os
import numpy as np
import matplotlib.pyplot as plt

def main():
    if len(sys.argv) != 3:
        print("Usage: python3 plot.py inputfile method")
        print("Example: python3 plot.py iris2d_mds.csv mds")
        sys.exit(1)

    inputfile = sys.argv[1]
    method = sys.argv[2].lower()

    # Check if input file exists
    if not os.path.isfile(inputfile):
        print(f"Error: Input file '{inputfile}' not found.")
        sys.exit(1)

    # Load 2D data (output from PCA or MDS)
    data = np.loadtxt(inputfile, delimiter=',')
    if data.shape[1] != 2:
        print("Error: Input file must contain exactly 2 columns (2D projection).")
        sys.exit(1)

    # Plot style and title
    method_names = {
        "pca1": "PCA1 (No Mean Subtraction)",
        "pca2": "PCA2 (With Mean Subtraction)",
        "pca3": "PCA3 (Vector Normalization)",
        "mds": "MDS (Exponentially Scaled Distances)"
    }
    title = method_names.get(method, method.upper())

    # Create scatter plot
    plt.figure(figsize=(7, 6))
    plt.scatter(data[:, 0], data[:, 1], s=30, c='blue', alpha=0.7, edgecolors='k')
    plt.title(title, fontsize=14, weight='bold')
    plt.xlabel("Component 1")
    plt.ylabel("Component 2")
    plt.grid(True, linestyle='--', alpha=0.5)

    # Save and show
    base_name = os.path.splitext(os.path.basename(inputfile))[0]
    output_img = f"{base_name}_plot.png"
    plt.tight_layout()
    plt.savefig(output_img, dpi=200)
    plt.show()

    print(f"Plot saved as {output_img}")
    
if __name__ == "__main__":
    main()
