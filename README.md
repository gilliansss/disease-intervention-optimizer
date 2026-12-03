Python-based Health economic tool to compare the cost-effectiveness of an intervention using Markov Simulation.

config.json contains data used as the base case and intervention. Can be changed. Base case data used is from :

Zhou, Y., Deng, H., Wang, G., Chen, S., Xing, A., Wang, Y., Zhao, H., Gao, J., & Wu, S. (2023). 
Cost-effectiveness of drug treatment for young and middle-aged stage 1 hypertensive patients with high risk. 
Journal of Global Health, 13, 04147. https://doi.org/10.7189/jogh.13.04147

Intervention data is a dummy number


#Repository structure

```text
disease-intervention-optimizer/
├── functions.py          # Core Markov transition matrix generators, simulation engine, and NMB/ICER utilities
├── run_simulation        # Run simulation using the data from config.json; calculate ICER
├── config.json           # Temporary data
└── README.md             # Project documentation
