import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import nashpy as nash

from scipy.spatial.distance import jensenshannon
from egttools import sample_unit_simplex
from itertools import product


def get_raw_data(path_to_raw_data: str) -> pd.DataFrame :
    df = pd.read_csv(path_to_raw_data)
    # dropping rows which do not have a prolific ID
    if "participant.label" in df.columns:
        df = df.dropna(subset=["participant.label"])
    return df


# def get_all_raw_data() -> pd.DataFrame :
#    TREATMENTS = ['fair', 'zero']
#    NB_SESSIONS = [7, 6]
#    PATH = './data/'
#    
#    all_raw_data = pd.DataFrame()
#    for i, treatment in enumerate(TREATMENTS):
#        for s in range(NB_SESSIONS[i]):
#            all_raw_data = pd.concat([all_raw_data, get_raw_data(PATH+f'{treatment}/{treatment}-session{s+1}.csv')])
#            
#    return all_raw_data



def get_participant_bonus_pairs(df: pd.DataFrame) -> pd.DataFrame : 
    cols = ['participant.label', 'participant.id_in_session', 'results.1.player.payoff_pounds']
    assert all(col in df.columns for col in cols)
    
    dataframe = df[cols].dropna().reset_index(drop=True)
    
    participant_bonus_pairs = '' # output for Prolific bulk payments
    bonus_list = []
    for _, row in dataframe.iterrows():
        if row['results.1.player.payoff_pounds']>0.:
            participant_bonus_pairs += row['participant.label']+','+str(np.round(row['results.1.player.payoff_pounds'],2))+'\n'
            bonus_list.append(row['results.1.player.payoff_pounds'])

    return dataframe, participant_bonus_pairs, bonus_list
        

def get_raw_data_timeout(df: pd.DataFrame) -> pd.DataFrame : 
    possible_timeouts = ['timeout',
                         'timeout_intro_instructions',
                         'timeout_task1_instructions',
                         'timeout_task1',
                         'timeout_task2_instructions',
                         'timeout_task2_comprehension',
                         'timeout_task2',
                         'timeout_task3_instructions',
    ]
    
    return df[df['participant.completion_status'].isin(possible_timeouts)]
    

def get_raw_data_completed(df: pd.DataFrame) -> pd.DataFrame : 
    
    return df.loc[df['participant.completion_status'] == 'completed']


def get_raw_data_task(df: pd.DataFrame,
                      task : str,
                      drop_columns_of_nan = True,
                     ) -> pd.DataFrame : 
    assert task in ['svo', 'crt', 'cg']
    
    cols = []
    for col in df.columns:
        condition = (('participant' in col) or ('session' in col) or (task in col) or ('game_theory' in col) or ('behavioural_experiment' in col) or (col=='Age') or (col=='Sex'))
        if condition:
            cols.append(col)
    
    output = df[cols]
    if drop_columns_of_nan:
        output = output.dropna(axis=1, how='all')
            
    return output


def compute_svo_slider(row : pd.Series,
                       degrees = True,  # if true returns in degrees, otherwise in radians
                      ) -> float:
    columns_self = ['svo.1.player.you1', 
                    'svo.1.player.you2', 
                    'svo.1.player.you3', 
                    'svo.1.player.you4', 
                    'svo.1.player.you5',
                    'svo.1.player.you6',
                   ]
    mean_allocation_self = row[columns_self].mean()
    
    columns_other = ['svo.1.player.other1', 
                    'svo.1.player.other2', 
                    'svo.1.player.other3', 
                    'svo.1.player.other4', 
                    'svo.1.player.other5',
                    'svo.1.player.other6',
                   ]
    mean_allocation_other = row[columns_other].mean()
    
    ratio = (mean_allocation_other - 50) / (mean_allocation_self - 50)
    
    if degrees:
        return np.degrees(np.arctan(ratio))
    else:
        return np.arctan(ratio)



def get_all_svo_slider(df : pd.DataFrame,
                       degrees : True,  # if true returns in degrees, otherwise in radians
                      ) -> list:
    output = []
    for _, row in df.iterrows():
        output.append(compute_svo_slider(row, degrees))
    
    return output


def plot_hist_svo_slider(svo_slider_values : list, bins : int):
    # Values from Murphy et al. (2011)
    bound_between_proself_and_prosocial = 22.45
    lower_bound_proself = -12.04
    upper_bound_prosocial = 57.15
    
    fig, ax = plt.subplots(figsize=(5, 3),)

    ax.hist(svo_slider_values, bins=bins, density=True)
    ax.axvline(np.mean(svo_slider_values), color='black', linestyle='--')
    ax.axvline(bound_between_proself_and_prosocial, color='red', linestyle='--')
    ax.set_title('Histogram of SVO Slider measure', size=15)
    ax.set_xlabel('SVO Slider measure (degrees)', size=15)
    ax.set_ylabel('frequency', size=15)
    ax.set_xlim(lower_bound_proself, upper_bound_prosocial)
    ax.set_ylim(0., 0.1)
    ax.text(-10, 0.08, "Individualistic", color="red", fontsize=10)
    ax.text(45, 0.08, "Prosocial", color="blue", fontsize=10)
    plt.show()
    
def barplot_likert(data : pd.Series,
                   title : str = 'Barplot',
                  ):
    likert_levels = [
                    'strongly disagree',
                    'disagree',
                    'neutral',
                    'agree',
                    'strongly agree',
                ]

    counts = data.dropna().value_counts().reindex(likert_levels, fill_value=0)
    
    # Plot
    fig, ax = plt.subplots(figsize=(10,5),)
    counts.plot(kind='bar', ax=ax)
    ax.set_xlabel('Response', size=15)
    ax.set_ylabel('Count', size=15)
    ax.set_title(title, size=15)
    ax.grid(axis='y')
    ax.tick_params(axis='both', which='major', labelsize=15)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.show()
    
    
#########################################################################################    
    
#########################################################################################


def payoffs_and_reference(final_split: float):
    payoffs_pl1 = np.array([.3, .2, .9, .4, 1.5, .6, final_split], dtype = float)
    payoffs_pl2 = np.array([.1, .6, .3, 1.2, .5, 1.8, final_split], dtype = float)
    experimental_reference = np.zeros(7)
    
    if np.isclose(final_split, 0):
        experimental_reference = np.array([0.19512195, 
                                           0.25609756, 
                                           0.26219512, 
                                           0.16463415, 
                                           0.07317073, 
                                           0.04268293, 
                                           0.00609756])
 
    
    elif np.isclose(final_split, 1.4):
        experimental_reference = np.array([0.22222222, 
                                           0.20061728, 
                                           0.10493827, 
                                           0.09259259, 
                                           0.10185185, 
                                           0.0308642, 
                                           0.24691358])
    
    return payoffs_pl1, payoffs_pl2, experimental_reference

        




def generate_strategies(p: float = 0.2):
    nb_turns = 3

    strategies = [
        np.full(nb_turns, p),
        np.full(nb_turns, .5),
        np.full(nb_turns, 1-p),
        np.linspace(p, 1-p, nb_turns),
        np.linspace(1-p, p, nb_turns),
    ]
    
    strategy_labels = [ 
                       'CL', 
                       'CM', 
                       'CH',
                       'LI', 
                       'LD',
    ]
    
    
    return strategy_labels, strategies






def generate_min(p1 : np.ndarray, p2: np.ndarray):
    nb_turns = 3
    assert (len(p1)==nb_turns and len(p2)==nb_turns)
    
    nb_steps = 2 * nb_turns + 1
    min_take = np.zeros(nb_steps, dtype=float)
    
    min_take[0] = p1[0]
    min_take[1] = (1-p1[0])*p2[0]
    min_take[2] = (1-p1[0])*(1-p2[0])*p1[1]
    min_take[3] = (1-p1[0])*(1-p2[0])*(1-p1[1])*p2[1]
    min_take[4] = (1-p1[0])*(1-p2[0])*(1-p1[1])*(1-p2[1])*p1[2]
    min_take[5] = (1-p1[0])*(1-p2[0])*(1-p1[1])*(1-p2[1])*(1-p1[2])*p2[2]
    min_take[6] = (1-p1[0])*(1-p2[0])*(1-p1[1])*(1-p2[1])*(1-p1[2])*(1-p2[2])
    
    return min_take


def generate_mins(strategies):
    nb_steps = 6
    nb_strategies = len(strategies)
    min_takes = np.zeros((nb_strategies, nb_strategies, nb_steps+1), dtype=float)
    
    for i, strategy_i in enumerate(strategies):
        for j, strategy_j in enumerate(strategies):
            min_takes[i,j,:] = generate_min(strategy_i, strategy_j)
    
    return min_takes


def generate_payoff(p1 : np.ndarray, 
                    p2: np.ndarray, 
                    payoffs_pl1 : np.ndarray, 
                    payoffs_pl2: np.ndarray,
                    wtr : float = 0,
                   ):
    assert -1. <= wtr <= 1.
    min_take = generate_min(p1, p2)
    
    return min_take @ (payoffs_pl1 + wtr * payoffs_pl2), min_take @ (payoffs_pl2 + wtr * payoffs_pl1)



def generate_payoffs(strategies: list,
                     payoffs_pl1 : np.ndarray, 
                     payoffs_pl2: np.ndarray,
                     wtr : float = 0,
                    ):
    
    nb_strategies = len(strategies)
    
    payoffs_x = np.zeros((nb_strategies, nb_strategies), dtype=float)
    payoffs_y = np.zeros((nb_strategies, nb_strategies), dtype=float)
    
    for i, strategy_i in enumerate(strategies):
        for j, strategy_j in enumerate(strategies):
            payoffs_x[i,j], payoffs_y[i,j] = generate_payoff(strategy_i,strategy_j,payoffs_pl1,payoffs_pl2, wtr)
#             print(f'if player 1 has strategy {strategy_i}')
#             print(f'if player 2 has strategy {strategy_j}')
#             print(f'player 1 gets {payoffs_x[i,j]} and player 2 gets {payoffs_y[i,j]}')
    
    return payoffs_x, payoffs_y


def check_equilibria(strategies, payoffsA, payoffsB, reference):
    t = generate_mins(strategies)
    
    eqs = nash.Game(payoffsA, payoffsB).vertex_enumeration()
    
    res = []
    
    for eq in eqs:
        p1 = eq[0]
        p2 = eq[1]
        take_distribution = np.einsum('i,ijk,j->k', p1, t, p2)  # shape (nb_steps+1,)

        tol=1.0e-4
        check = (take_distribution>-tol).all() and (take_distribution<1.+tol).all() and np.isclose(take_distribution.sum(),1.)

        assert check

        take_distribution = np.clip(take_distribution, 0., 1.)
        take_distribution /= take_distribution.sum()
        err = jensenshannon(take_distribution, reference)
        res.append(err)

#         print(np.round(p1,3), np.round(p2,3), np.round(take_distribution,3), np.round(err,3))

    if len(res) > 0:
        return np.mean(np.array(res)), min(res)
    else:
        return (np.inf, np.inf)
    




def run_asymmetric_replicator(nb_runs : int,
                    T : int,
                    payoff_matrix_x : np.ndarray,
                    payoff_matrix_y : np.ndarray,
                    nmax : int = 1.0e6,
                    tol : float = 1.0e-4,
                   ):
    import warnings
    warnings.filterwarnings("ignore")
    
    nb_strategies = payoff_matrix_x.shape[0]
    
    nb_timepoints = 100*T
    timepoints = np.linspace(0, T, nb_timepoints)

    game = nash.Game(payoff_matrix_x, payoff_matrix_y)

    results_x = np.zeros((nb_runs, nb_timepoints, nb_strategies), dtype=float)
    results_y = np.zeros((nb_runs, nb_timepoints, nb_strategies), dtype=float)
    
    count = 0
    count_sim = 0
    while count < nmax and count_sim < nb_runs:
        x0 = sample_unit_simplex(nb_strategies)
        y0 = sample_unit_simplex(nb_strategies)

#         x0, y0 = np.random.dirichlet(alpha=nb_strategies*[1.1], size=2)
        
        xs, ys = game.asymmetric_replicator_dynamics(x0=x0, y0=y0, timepoints=timepoints)
        
        checkx = (xs>-tol).all() and (xs<1.+tol).all() and np.allclose(xs.sum(axis=1),1.)
        checky = (ys>-tol).all() and (ys<1.+tol).all() and np.allclose(ys.sum(axis=1),1.)

        if checkx and checky:
            results_x[count_sim,:,:]=np.clip(xs, 0., 1.)
            results_y[count_sim,:,:]=np.clip(ys, 0., 1.)
            count_sim += 1
        
        count+=1
        
    if count == nmax:
        print(f"Reached maximum number of iterations {nmax}.")
    if count_sim == nb_runs:
        print(f"Reached desired number of runs {nb_runs} in {count} iterations.")
        avg_x = results_x.mean(axis=0)
        avg_y = results_y.mean(axis=0)
        print('done')
    
    return timepoints, results_x, avg_x, results_y, avg_y
        
    

    




