import numpy as np
import json
import copy
from scipy.stats import beta, gamma

with open ("config.json","r") as f:
    config= json.load(f)

states= config["states"]
raw_clinical_input= config["raw_clinical_input"]

def calc_beta(datas):
    mean=datas["mean"]
    ci_upper=datas["ci_upper"]
    ci_lower=datas["ci_lower"]
    se= (ci_upper-ci_lower)/3.92
    variance= se**2
    phi = (mean * (1 - mean) / variance) - 1
    alpha = mean * phi
    beta_param = (1 - mean) * phi
    dist= beta(a=alpha, b=beta_param, loc=0, scale=1)
    return dist

def calc_gamma(datas):
    mean=datas.get("rate_per_1000", datas.get("mean"))
    ci_upper=datas["ci_upper"]
    ci_lower=datas["ci_lower"]
    se= (ci_upper-ci_lower)/3.92
    shape=(mean/se)**2
    scale=(se**2)/mean
    dist= gamma(a=shape, scale=scale)
    return dist

def calc_dist(datas):
    if datas["distribution"]== "fixed":
        dist= datas["mean"]
    elif datas["distribution"]=="gamma":
        dist= calc_gamma(datas)
    else: 
        dist= calc_beta(datas)
    return dist

#Transition Matrix Distibution
def generate_transmat_dist(raw_clinical_input):
    transmat_dist= np.zeros((len(states),len(states)),dtype=object)
    kind_matrix= np.full((len(states),len(states)),"fixed",dtype=object)
    for key,datas in raw_clinical_input.items():
        state_from = int(key[1])-1
        state_to= int(key[-1])-1
        kind_matrix[state_from][state_to]= datas["distribution"]
        if datas["distribution"]=="beta":
            transmat_dist[state_from][state_to] = calc_beta(datas)
        elif datas["distribution"]=="fixed":
            transmat_dist[state_from][state_to]=datas["mean"]
        else:
            transmat_dist[state_from][state_to] = calc_gamma(datas)
    return transmat_dist, kind_matrix

#Distribution outside of transition matrix
def generate_distribution(datas):
    distributions = np.empty(len(states), dtype=object)
    kind_matrix= np.empty((len(states)),dtype=object)
    for i,state_name in enumerate(states):
        var= datas[state_name]
        if isinstance(var, dict) and "distribution" not in var:
            dist=np.empty(len(var), dtype=object)
            dist_kind= np.empty(len(var), dtype=object)
            for idx, x in enumerate(var):
                new_dist=calc_dist(var[x])
                dist[idx]=new_dist
                dist_kind[idx]=var[x]["distribution"]
        else:
            dist= calc_dist(var)
            dist_kind= var["distribution"]
        
        distributions[i]=dist
        kind_matrix[i]= dist_kind
    return distributions, kind_matrix

def generate_intervention_dist(distribution, kind_matrix, intervention, category):
    intervention_step= intervention["intervention_step"]
    state_from= int(intervention_step[1])-1
    state_to= int(intervention_step[-1])-1
    state= intervention["state"]
    state_idx= int(state[1])-1
    var= intervention[category]
    
    intervention_dist=copy.deepcopy(distribution)
    kind_matrix= copy.deepcopy(kind_matrix)
    if category == "reduced_rate":
        kind_matrix[state_from][state_to]= var["distribution"]
        #Reduced rate changes transition matrix
        if var["distribution"] == "fixed":
            intervention_dist[state_from][state_to] = var["mean"]
        elif var["distribution"] == "gamma": #Gamma distribution
            intervention_dist[state_from][state_to] = calc_gamma(var)
        else: #Beta distribution
            intervention_dist[state_from][state_to] = calc_beta(var)    
        return intervention_dist, kind_matrix
    else: #cost or qaly
        if var["distribution"] == "fixed":
                dist= var["mean"]
        elif var["distribution"]=="gamma":
            dist= calc_gamma(var)
        else:
            dist= calc_beta(var)
        #Save the new distribution
        base_cell= intervention_dist[state_idx]
        base_kind=kind_matrix[state_idx]
        if var["type"]== "addition":
            if isinstance(base_cell, np.ndarray):
                new_dist= np.append(base_cell,dist)
                intervention_dist[state_idx]= new_dist
                new_kind= np.append(base_kind, var["distribution"])
                kind_matrix[state_idx]= new_kind
            else:
                intervention_dist[state_idx]=  np.array([base_cell,dist], dtype=object)
                kind_matrix[state_idx]= np.array(base_kind,var["distribution"], dtype=object)
        else:
            if isinstance(base_cell, np.ndarray):
                for idx, key in enumerate(distribution[state_idx]):
                    if var["type"] == key:
                        intervention_dist[state_idx][idx]= dist
                        kind_matrix[state_idx][idx]= var["distribution"]
                        break
            else:
                intervention_dist[state_idx]= dist
                kind_matrix[state_idx]=var["distribution"]
        return intervention_dist, kind_matrix

def transmat_sampling(dist_matrix, kind_matrix,seed):
    transmat= np.zeros((len(states),len(states)))
    for state_from in range(len(states)):
        for state_to in range(len(states)):
            if not hasattr(dist_matrix[state_from][state_to], "rvs"):
                transmat[state_from][state_to]= dist_matrix[state_from][state_to]
                continue
            if dist_matrix[state_from][state_to]==0:
                transmat[state_from][state_to]= dist_matrix[state_from][state_to]
            else:
                if kind_matrix[state_from][state_to]=="gamma":
                    r= dist_matrix[state_from][state_to].rvs(random_state=seed)/1000
                    probs= 1-np.exp(-r)
                    transmat[state_from][state_to]= probs
                elif kind_matrix[state_from][state_to] == "beta":
                    r= dist_matrix[state_from][state_to].rvs(random_state=seed)
                    transmat[state_from][state_to]= r
                
    for i in range(len(states)):
        transmat[i][i]= 1- sum(transmat[i])    
    return transmat

def sampling(dist_matrix, kind_matrix, seed):
    score= np.empty(len(states))
    for i in range(len(dist_matrix)):
        if isinstance(dist_matrix[i], np.ndarray):
            temp=0
            for y in range(len(dist_matrix[i])):
                temp=temp+dist_matrix[i][y].rvs(random_state=seed) if hasattr(dist_matrix[i][y],"rvs") else dist_matrix[i][y]
            score[i]=temp
        else: 
            if dist_matrix[i]==0:
                score[i]=0
            else:
                score[i]=dist_matrix[i].rvs(random_state=seed) if hasattr(dist_matrix[i], "rvs") else dist_matrix[i]
    return score

def markov_sim(n_year, transmat):
    cohort= np.empty((n_year+1,len(states))) #Create array of row (number of iteration +1 for Year 0) and column (states)
    cohort[0] = [100000,0,0,0,0,0,0] #Initialize simulation with all patients in S1
    for i in range(1, n_year+1):
            cohort[i]= cohort[i-1] @ transmat
    return cohort

def total_qaly_cost(cohort,ute_score, cost_annual):
    qaly_total=0
    cost_total=0
    discount_rate= config['parameter']['discount_rate']
    for i in range(len(cohort)): #Loop over the years
        discount= 1/((1+discount_rate)**i)
        qaly_total= qaly_total+((cohort[i]@ ute_score)*discount)
        cost_total=cost_total+((cohort[i]@ cost_annual)*discount)
    return qaly_total, cost_total    

def psa(n_iteration, transmat_dist, utility_distribution, cost_distribution,seeds):
    psa_qaly= np.empty(n_iteration)
    psa_cost= np.empty(n_iteration)
    for i in range(n_iteration):
        seed=seeds[i]
        transmat= transmat_sampling(*transmat_dist,seed)
        cohort= markov_sim(10, transmat)
        ute_score= sampling(*utility_distribution,seed)
        annual_cost= sampling(*cost_distribution,seed)
        qaly_total, cost_total = total_qaly_cost(cohort, ute_score, annual_cost)
        psa_qaly[i]=qaly_total
        psa_cost[i]= cost_total
    return psa_qaly, psa_cost


