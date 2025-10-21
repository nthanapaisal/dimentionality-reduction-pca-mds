#!/usr/bin/env python3
import sys
import os
import numpy as np

def main():
    if len(sys.argv) != 3:
        print("Usage: python3 pca3.py inputfile outputfile")
        sys.exit(1)

    inputfile = sys.argv[1]
    outputfile = sys.argv[2]

    # Check if input file exists
    if not os.path.isfile(inputfile):
        print(f"Error: Input file '{inputfile}' not found.")
        sys.exit(1)

    # Load dataset (comma-separated, no headers)
    data = np.loadtxt(inputfile, delimiter=',')

    # --- Step 1: Mean subtraction (center each feature) ---
    mu = np.mean(data, axis=0)
    centered_data = data - mu

    # --- Step 2: Normalize each sample vector by its L2 norm ---
    norms = np.linalg.norm(centered_data, axis=1, keepdims=True)
    # Avoid division by zero (if xi = 0)
    norms[norms == 0] = 1.0
    x_hat = centered_data / norms

    # --- Step 3: Compute mean of normalized vectors ---
    mu_hat = np.mean(x_hat, axis=0)

    # --- Step 4: Compute covariance matrix ---
    diff = x_hat - mu_hat
    cov_matrix = np.dot(diff.T, diff) / (x_hat.shape[0] - 1)

    # --- Step 5: Eigen decomposition ---
    eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)

    # --- Step 6: Sort eigenvectors by descending eigenvalues ---
    idx = np.argsort(eigenvalues)[::-1]
    eigenvectors = eigenvectors[:, idx]

    # --- Step 7: Project onto first 2 principal components ---
    reduced_data = np.dot(x_hat, eigenvectors[:, :2])

    # --- Step 8: Overwrite output file if it exists ---
    if os.path.exists(outputfile):
        os.remove(outputfile)

    # --- Step 9: Save reduced 2D data ---
    np.savetxt(outputfile, reduced_data, delimiter=',')

    print(f"Normalized PCA (vector normalization) completed. Output saved to {outputfile}")

if __name__ == "__main__":
    main()
