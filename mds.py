#!/usr/bin/env python3
import sys
import os
import numpy as np

def main():
    if len(sys.argv) != 4:
        print("Usage: python3 mds.py inputfile outputfile alpha")
        sys.exit(1)

    inputfile = sys.argv[1]
    outputfile = sys.argv[2]
    alpha = float(sys.argv[3])

    if not (0 <= alpha <= 1):
        print("Error: alpha must be between 0 and 1.")
        sys.exit(1)

    # Check if input file exists
    if not os.path.isfile(inputfile):
        print(f"Error: Input file '{inputfile}' not found.")
        sys.exit(1)

    # Load dataset (comma-separated, no headers)
    data = np.loadtxt(inputfile, delimiter=',')
    n = data.shape[0]

    # --- Step 1: Compute pairwise squared Euclidean distances ---
    D_squared = np.sum((data[:, np.newaxis, :] - data[np.newaxis, :, :]) ** 2, axis=2)

    # --- Step 2: Apply exponential scaling from the formula ---
    # distance = (|x_i - x_j|^2)^(alpha / 2)
    D = D_squared ** (alpha / 2)

    # --- Step 3: Classical MDS (double-centering) ---
    J = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * J @ (D ** 2) @ J

    # --- Step 4: Eigen decomposition ---
    eigenvalues, eigenvectors = np.linalg.eigh(B)

    # --- Step 5: Sort by descending eigenvalues ---
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]

    # --- Step 6: Take top 2 eigenvectors and scale ---
    L = np.diag(np.sqrt(np.maximum(eigenvalues[:2], 0)))  # avoid negatives
    X_2d = eigenvectors[:, :2] @ L

    # --- Step 7: Overwrite output file if it exists ---
    if os.path.exists(outputfile):
        os.remove(outputfile)

    # --- Step 8: Save reduced coordinates ---
    np.savetxt(outputfile, X_2d, delimiter=',')

    print(f"MDS completed with alpha={alpha}. Output saved to {outputfile}")

if __name__ == "__main__":
    main()
