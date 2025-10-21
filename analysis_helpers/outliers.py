#!/usr/bin/env python3
import sys
import os
import numpy as np

def main():

    inputfile = "./iris.txt"

    # Check if input file exists
    if not os.path.isfile(inputfile):
        print(f"Error: Input file '{inputfile}' not found.")
        sys.exit(1)

    # Load dataset (comma-separated, no headers)
    data = np.loadtxt(inputfile, delimiter=',')
    norms = np.linalg.norm(data, axis=1)
    z = (norms - norms.mean()) / norms.std()

    idx_min = np.argmin(z)
    idx_max = np.argmax(z)
    
    print("Smallest z-score sample:", data[idx_min], z[idx_min])
    print("Largest z-score sample:", data[idx_max], z[idx_max])
    # Smallest z-score sample: [4.5 2.3 1.3 0.3] -1.8229957056938086
    # Largest z-score sample: [7.7 3.8 6.7 2.2] 2.2771691627573762

    data_outlier = np.vstack([data, [10.1, 5.8, 11.7, 5.2]])
    np.savetxt("./irisoutlier_pca1.txt", data_outlier, fmt="%.4f", delimiter=",")
    data_outlier = np.vstack([data, [7.7, 6.0, 6.7, 2.2]])
    np.savetxt("./irisoutlier_pca2.txt", data_outlier, fmt="%.4f", delimiter=",")
    data_outlier = np.vstack([data, [4.0, 15.0, 0.2, 0.01]])
    np.savetxt("./irisoutlier_pca3.txt", data_outlier, fmt="%.4f", delimiter=",")

if __name__ == "__main__":
    main()
