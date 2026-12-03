from functions import *
import json

#Extract data from config.json
with open ("config.json","r") as f:
    config= json.load(f)

states= config["states"]
raw_clinical_input= config["raw_clinical_input"]
cost_annual= config["cost_annual_USD"]
health_utility=config["health_utility_score"]

#distribution
transmat_dist= generate_transmat_dist(raw_clinical_input)
cost_dist=generate_distribution(cost_annual)
utility_dist= generate_distribution(health_utility)

n_iteration=100 #Number of simulation iteration

#Generate seed so sampling for base case and intervention will be the same for every iteration
rng= np.random.default_rng()
seeds= rng.choice(10000000, size=n_iteration, replace=False)

#PSA Base case
psa_qaly_base,psa_cost_base= psa(n_iteration, transmat_dist, utility_dist, cost_dist,seeds)

#Intervention
intervention=config["intervention"]
#Go through all the intervention items
cost_int_dist= generate_intervention_dist(*cost_dist,intervention,"cost_change")
for i in intervention:
    if i == "reduced_rate":
        transmat_int_dist=generate_intervention_dist(*transmat_dist, intervention, "reduced_rate")
    elif i == "qaly_change":
        utility_int_dist=generate_intervention_dist(*utility_dist, intervention, "qaly_change")

if "reduced_rate" not in intervention:
    transmat_int_dist= transmat_dist

if "qaly_change" not in intervention:
    utility_int_dist= utility_dist
#PSA Intervention
psa_qaly_int,psa_cost_int= psa(n_iteration, transmat_int_dist, utility_int_dist, cost_int_dist,seeds)


#Incremental Cost-Effectiveness Ratio
delta_u= psa_qaly_int - psa_qaly_base
delta_c= psa_cost_int - psa_cost_base

#95% Confidence Interval
ci_u= np.percentile(delta_u,[2.5,97.5])
ci_c= np.percentile(delta_c,[2.5,97.5])

du_mean= np.mean(ci_u)
dc_mean= np.mean(ci_c)

icer= dc_mean/du_mean
print(icer)