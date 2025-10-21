## Install
source ~/miniconda3/bin/activate && 
conda create -n ml python=3.11 && 
conda activate ml && 
conda install pandas && 
conda install numpy && 
conda install scikit-learn && 
conda install matplotlib

## Run
    # python3 pca1.py inputfile outputfile 
    # Exampe : python3 pca1.py irises.csv irises2d.csv
    # python3 pca2.py inputfile outputfile 
    # Exampe : python3 pca2.py irises.csv irises2d.csv
    # python3 pca3.py inputfile outputfile 
    # Exampe : python3 pca3.py irises.csv irises2d.csv 
    # python3 mds.py inputfile outputfile alpha
    # Example : python3 mds.py irises.csv irises2d.csv 0.1