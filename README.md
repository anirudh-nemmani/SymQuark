# SymQuark

This repository contains the data files, scripts, and results of the paper titles "Gravitational-wave reconstruction of quark-matter equation of state".

Arxiv: http://arxiv.org/abs/2612.04193

DOI:

## Structure of the repository

Data files are stored in the `data` directory. Scripts are stored in the `scripts` directory. Results are stored in the `results` directory.

The `data` directory contains the raw data files used in the analysis like the TOV solutions for the dataset-A and dataset-B used in the paper. The `misc` directory contains miscellaneous files (e.g. Sly4 TOV solutions) used for plotting and analysis. The `gw-results` directory contains the results of the gravitational-wave PE posteriors used in the paper (obtained from bilby-pipe injections)).

The `scripts` directory contains the Python scripts used to analyze the data. This contains all the plotting, analysis scripts used in the paper.

The `results` directory contains the results of the analysis. This contains the Symbolic Regression results and the EOS posterior results used in the paper.

The `plots` directory contains the plots used in the paper.

If you want to reproduce the results, you can run the scripts in the `scripts` directory. If you face any problems, please contact me at anemmani@camk.edu.pl
