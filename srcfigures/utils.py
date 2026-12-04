import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import nashpy as nash

from scipy.spatial.distance import jensenshannon
from egttools import sample_unit_simplex
from itertools import product

from scipy.special import expit, log_expit, softmax
from scipy.optimize import minimize_scalar, minimize

from dataclasses import dataclass
from typing import Callable, Sequence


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
        

################################################ AQRE





def qre_log_probs(payoffs_A, payoffs_B, lam):
    """
    Compute log outcome probabilities under logit AQRE.

    Player A moves at even indices, B at odd indices.
    The last index represents a mandatory terminal outcome.

    lam = 0: random choice (50/50) at each decision node.
    lam > 0: increasing sensitivity to expected payoffs.
    """
    a = np.asarray(payoffs_A, dtype=float)
    b = np.asarray(payoffs_B, dtype=float)

    if a.ndim != 1 or b.shape != a.shape or a.size == 0:
        raise ValueError("Payoff arrays must be nonempty and equal length.")

    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("Payoffs must be finite.")

    if not np.isfinite(lam) or lam < 0:
        raise ValueError("lambda must be finite and nonnegative.")

    payoffs = np.column_stack((a, b))
    n = len(a)

    # Terminal continuation value for both players
    future_value = payoffs[-1].copy()

    log_stop = np.empty(n - 1)
    log_continue = np.empty(n - 1)

    # Backward induction
    for i in range(n - 2, -1, -1):
        mover = i % 2  # 0 = A, 1 = B

        stop_utility = payoffs[i, mover]
        continue_utility = future_value[mover]

        delta = lam * (stop_utility - continue_utility)

        log_stop[i] = log_expit(delta)
        log_continue[i] = log_expit(-delta)

        p_stop = expit(delta)
        p_continue = expit(-delta)

        # Expected payoffs conditional on reaching step i
        future_value = (
            p_stop * payoffs[i]
            + p_continue * future_value
        )

    # Convert conditional decisions to outcome probabilities
    log_survival = np.r_[0.0, np.cumsum(log_continue)]

    logp = np.empty(n)
    logp[:-1] = log_survival[:-1] + log_stop
    logp[-1] = log_survival[-1]

    return logp



def qre_probabilities(payoffs_A, payoffs_B, lam):
    """Return the predicted probability of each outcome."""
    return np.exp(qre_log_probs(payoffs_A, payoffs_B, lam))



def evaluate_qre(payoffs_A, payoffs_B, outcomes, lam):
    """
    Evaluate AQRE against experimental outcome counts.

    Returns probabilities, expected counts, log-likelihood,
    mean negative log-likelihood, and multinomial deviance.
    """
    counts = np.asarray(outcomes, dtype=float)
    logp = qre_log_probs(payoffs_A, payoffs_B, lam)

    if (
        counts.shape != logp.shape
        or not np.isfinite(counts).all()
        or np.any(counts < 0)
        or counts.sum() <= 0
    ):
        raise ValueError(
            "outcomes must match the payoff arrays, "
            "contain nonnegative counts, and have a positive total."
        )

    N = counts.sum()
    probabilities = np.exp(logp)

    # Multinomial log-likelihood (excluding constant)
    log_likelihood = float(np.dot(counts, logp))

    # Deviance relative to the saturated empirical model
    mask = counts > 0
    deviance = 2 * np.sum(
        counts[mask] *
        (np.log(counts[mask] / N) - logp[mask])
    )

    return {
        "lambda": lam,
        "probabilities": probabilities,
        "predicted_counts": N * probabilities,
        "log_likelihood": log_likelihood,
        "mean_negative_log_likelihood": -log_likelihood / N,
        "deviance": max(0.0, float(deviance)),
        "jensen_shannon_distance": float(jensenshannon(counts/N, probabilities,)),
        "kl_divergence": max(0.0, float(deviance/(2*N))),
    }


def fit_lambda(payoffs_A, payoffs_B, outcomes, upper_bound=20.0):
    """
    Estimate lambda by maximizing multinomial likelihood.

    The search interval is [0, upper_bound].
    """
    if not np.isfinite(upper_bound) or upper_bound <= 0:
        raise ValueError("upper_bound must be finite and positive.")

    counts = np.asarray(outcomes, dtype=float)

    # Validate inputs
    evaluate_qre(payoffs_A, payoffs_B, counts, 0.0)

    def objective(lam):
        logp = qre_log_probs(payoffs_A, payoffs_B, lam)
        return -float(np.dot(counts, logp))

    result = minimize_scalar(
        objective,
        bounds=(0.0, upper_bound),
        method="bounded",
    )

    # Explicitly check boundaries as well
    best_lam = min(
        (0.0, result.x, upper_bound),
        key=objective
    )

    return evaluate_qre(
        payoffs_A, payoffs_B, counts, best_lam
    )



################################################ LEVEL - K


@dataclass
class LevelKFit:
    weights: np.ndarray                      # P(level=k), k=0,...,max_k
    outcome_probabilities: np.ndarray        # fitted probability of each outcome
    expected_counts: np.ndarray              # total observed * outcome_probabilities
    log_likelihood: float                    # multinomial log-likelihood, no constant
    mean_neg_log_likelihood: float
    deviance: float                          # 2 * (saturated LL - fitted LL)
    kl_divergence: float                     # deviance / (2 * number of games)
    aic: float
    bic: float
    converged: bool
    stop_probabilities: np.ndarray           # [level, player (A=0/B=1), node]
    pairwise_outcomes: np.ndarray            # [level_A, level_B, outcome]

        
def _level0_stop_probability(
    level0,
    node: int,
    player: int,
    a: np.ndarray,
    b: np.ndarray,
) -> float:                                  # return the probability [p] of playing take at node [node]
    n = len(a)
    if isinstance(level0, str):
        if level0 == "random_actions":
            p = 0.5
        elif level0 == "uniform_outcomes":
            p = 1.0 / (n - 1 - node)
        elif level0 == "always_stop":
            p = 1.0
        elif level0 == "always_pass":
            p = 0.0
        elif level0 == "payoff_max":
            if player == 0:
                idx = np.argmax(a)
            else:
                idx = np.argmax(b)
            if idx < n and node == idx:
                p = 1.0
            else:
                p = 0.0
        else:
            raise ValueError(f"Unknown level0 definition: {level0!r}")
            
    elif callable(level0):
        p = level0(node, "A" if player == 0 else "B", a, b)
        
    else:
        specification = np.asarray(level0, dtype=float)
        if specification.ndim == 0:
            p = float(specification)
        elif specification.shape == (n - 1,):
            p = float(specification[node])
        else:
            raise ValueError("level0 must be a scalar or an array of length n-1")
            
    p = float(p)
    if not np.isfinite(p) or not 0 <= p <= 1:
        raise ValueError(f"Invalid level-0 stop probability at node {node}: {p}")
    return p



def fit_level_k(
    payoffs_A: Sequence[float],
    payoffs_B: Sequence[float],
    outcomes: Sequence[int],
    max_k: int,
    level0,
    tremble: float = 0.0,
    n_starts: int = 8,
    random_state: int = 0,
) -> LevelKFit:
    """Fit a common independent level distribution for both players.

    A level-k player (k>=1) best responds to a level-(k-1) opponent.
    The player anticipates that their own future moves follow level k.
    Each player's level is drawn once at the start of the game.

    level0 may be a named rule, stop probability, node-wise stop-probability
    array, or callable (node, player_name, payoffs_A, payoffs_B) -> probability.
    tremble is an optional probability of replacing a chosen action by a
    uniformly random stop/pass action, independently at each decision node.
    """
    a = np.asarray(payoffs_A, dtype=float)
    b = np.asarray(payoffs_B, dtype=float)
    counts = np.asarray(outcomes, dtype=float)

    if a.ndim != 1 or b.shape != a.shape or counts.shape != a.shape or len(a) < 2:
        raise ValueError("payoffs_A, payoffs_B, outcomes must be 1D, equal-length arrays (n>=2)")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError("Payoffs must be finite")
    if not np.all(np.isfinite(counts)) or np.any(counts < 0) or np.any(counts != np.floor(counts)):
        raise ValueError("outcomes must contain nonnegative integer counts")
    if np.sum(counts) == 0:
        raise ValueError("outcomes must include at least one observed game")
    if not isinstance(max_k, (int, np.integer)) or max_k < 0:
        raise ValueError("max_k must be a nonnegative integer")
    if not np.isfinite(tremble) or not 0 <= tremble <= 1:
        raise ValueError("tremble must lie in [0,1]")
    if not isinstance(n_starts, int) or n_starts < 1:
        raise ValueError("n_starts must be a positive integer")

    n = len(a)
    m = max_k + 1
    utilities = (a, b)
    policies = np.full((m, 2, n - 1), np.nan) # number of reasoning levels x 2 players x number of decisions

    # Level 0: exogenously specified behavior at nodes belonging to each player.
    for node in range(n - 1):
        player = node % 2
        p = _level0_stop_probability(level0, node, player, a, b)
        policies[0, player, node] = (1 - tremble) * p + tremble / 2

    # Backward dynamic programming for each higher level and each player.
    # Higher-level policies
    for k in range(1, m):
        for player in (0, 1):

            # Terminal payoff if every preceding decision is passed
            V_next = utilities[player][-1]

            for node in reversed(range(n - 1)):
                stop_payoff = utilities[player][node]
                current_player = node % 2

                if current_player == player:
                    # Choose optimal action against the
                    # opponent's level-(k-1) strategy
                    optimal_stop = float(stop_payoff >= V_next)

                    p_stop = (
                        (1 - tremble) * optimal_stop
                        + tremble * .5
                    )

                    policies[k, player, node] = p_stop

                else:
                    # Opponent follows level-(k-1) policy
                    p_stop = policies[k - 1, current_player, node]

                # Expected payoff conditional on reaching node
                V_current = (
                    p_stop * stop_payoff
                    + (1 - p_stop) * V_next
                )

                V_next = V_current

    # Conditional outcome probabilities for every possible pair of types.
    pairwise = np.zeros((m, m, n))
    survival = np.ones((m, m))
    for node in range(n - 1):
        if node % 2 == 0:
            p_stop = policies[:, 0, node][:, None]
        else:
            p_stop = policies[:, 1, node][None, :]
        pairwise[:, :, node] = survival * p_stop
        survival = survival * (1 - p_stop)
    pairwise[:, :, -1] = survival

    if not np.allclose(pairwise.sum(axis=2), 1):
        raise RuntimeError("Outcome probabilities failed to sum to one")
    uncovered = np.flatnonzero((counts > 0) & (pairwise.sum(axis=(0, 1)) == 0))
    if len(uncovered):
        raise ValueError(
            f"Observed outcomes {uncovered.tolist()} are impossible under this model. "
            "Choose a different level0 definition or a positive tremble."
        )

    def mixture_probs(weights: np.ndarray) -> np.ndarray:
        return np.einsum("a,b,abt->t", weights, weights, pairwise, optimize=True)

    observed = counts > 0

    def negative_log_likelihood(theta: np.ndarray) -> float:
        weights = softmax(np.r_[0.0, theta])
        p = mixture_probs(weights)
        if np.any(p[observed] <= 0):
            return np.inf
        return -float(counts[observed] @ np.log(p[observed]))

    if max_k == 0:
        weights = np.array([1.0])
        converged = True
    else:
        rng = np.random.default_rng(random_state)
        starting_points = [np.zeros(max_k)] + [
            rng.normal(0.0, 1.5, size=max_k) for _ in range(n_starts - 1)
        ]
        solutions = [
            minimize(
                negative_log_likelihood,
                start,
                method="L-BFGS-B",
                bounds=[(-30.0, 30.0)] * max_k,
                options={"maxiter": 3000, "ftol": 1e-12},
            )
            for start in starting_points
        ]
        best = min(solutions, key=lambda result: result.fun)
        weights = softmax(np.r_[0.0, best.x])
        converged = bool(best.success)

    probabilities = mixture_probs(weights)
    total = float(counts.sum())
    log_likelihood = float(counts[observed] @ np.log(probabilities[observed]))
    empirical = counts / total
    saturated_ll = float(counts[observed] @ np.log(empirical[observed]))
    deviance = max(0.0, 2 * (saturated_ll - log_likelihood))
    parameter_count = max_k

    return LevelKFit(
        weights=weights,
        outcome_probabilities=probabilities,
        expected_counts=total * probabilities,
        log_likelihood=log_likelihood,
        mean_neg_log_likelihood =  - log_likelihood / total,
        deviance=deviance,
        kl_divergence=deviance / (2 * total),
        aic=2 * parameter_count - 2 * log_likelihood,
        bic=parameter_count * np.log(total) - 2 * log_likelihood,
        converged=converged,
        stop_probabilities=policies,
        pairwise_outcomes=pairwise,
    )




