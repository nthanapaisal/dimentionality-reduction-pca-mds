#!/usr/bin/env python3
import sys
import os
import numpy as np

def main():
    if len(sys.argv) != 3:
        print("Usage: python3 pca2.py inputfile outputfile")
        sys.exit(1)

    inputfile = sys.argv[1]
    outputfile = sys.argv[2]

    # Check if input file exists
    if not os.path.isfile(inputfile):
        print(f"Error: Input file '{inputfile}' not found.")
        sys.exit(1)

    # Load dataset (comma-separated, no headers)
    data = np.loadtxt(inputfile, delimiter=',')

    # PCA WITH mean subtraction
    # Step 1: Subtract mean of each feature (column-wise)
    mean_vector = np.mean(data, axis=0)
    centered_data = data - mean_vector

    # Step 2: Compute covariance matrix
    cov_matrix = np.dot(centered_data.T, centered_data) / (data.shape[0] - 1)

    # Step 3: Use eigh() for symmetric covariance matrix
    eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)

    # Step 4: Sort eigenvectors by descending eigenvalues
    idx = np.argsort(eigenvalues)[::-1]
    eigenvectors = eigenvectors[:, idx]

    # Step 5: Project data to first 2 principal components
    reduced_data = np.dot(centered_data, eigenvectors[:, :2])

    # Overwrite output file if it already exists
    if os.path.exists(outputfile):
        os.remove(outputfile)

    # Step 6: Save reduced data to file
    np.savetxt(outputfile, reduced_data, delimiter=',')

    print(f"PCA (with mean subtraction) completed. Output saved to {outputfile}")

if __name__ == "__main__":
    main()
