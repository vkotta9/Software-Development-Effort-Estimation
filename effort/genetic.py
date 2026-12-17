"""Genetic algorithm for feature selection.

Each individual is a True/False mask over the columns. Fitness is the
cross-validated mean absolute error of a gradient-boosting model trained on the
masked columns. Defaults match the report's GeneticSelectionCV settings.
"""
from dataclasses import dataclass

import numpy as np
from joblib import Parallel, delayed
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import cross_val_score


@dataclass
class GAResult:
    features: list
    score: float       # cross-validated MAE of the best subset
    history: list      # best MAE after each generation
    evaluated: int     # distinct subsets tried


def select_features(X, y, population=100, generations=50, crossover=0.5, mutation=0.2,
                    gene_swap=0.5, gene_flip=0.04, tournament=3, patience=10,
                    cv=5, seed=1, n_jobs=-1, verbose=False):
    rng = np.random.default_rng(seed)
    n = X.shape[1]
    values, target = X.to_numpy(), np.asarray(y)
    cache = {}

    def fitness(mask):
        if not any(mask):
            return -np.inf
        model = GradientBoostingRegressor(random_state=seed)
        return cross_val_score(model, values[:, list(mask)], target, cv=cv,
                               scoring="neg_mean_absolute_error").mean()

    def score(pop):
        todo = list({tuple(map(bool, ind)) for ind in pop} - cache.keys())
        cache.update(zip(todo, Parallel(n_jobs=n_jobs)(delayed(fitness)(m) for m in todo)))
        return np.array([cache[tuple(map(bool, ind))] for ind in pop])

    pop = rng.random((population, n)) < 0.5
    fit = score(pop)
    best, best_fit, stale = pop[fit.argmax()].copy(), fit.max(), 0
    history = [-best_fit]

    for gen in range(1, generations + 1):
        # Selection: each parent is the fittest of a few random individuals.
        entrants = rng.integers(0, population, (population, tournament))
        children = pop[entrants[np.arange(population), fit[entrants].argmax(axis=1)]].copy()

        # Uniform crossover between neighbouring pairs.
        for i in range(0, population - 1, 2):
            if rng.random() < crossover:
                swap = rng.random(n) < gene_swap
                children[i, swap], children[i + 1, swap] = (
                    children[i + 1, swap].copy(), children[i, swap].copy())

        # Mutation: occasionally flip a feature on or off.
        for child in children:
            if rng.random() < mutation:
                child ^= rng.random(n) < gene_flip

        children[0] = best      # elitism: the best mask always survives
        pop, fit = children, score(children)
        if fit.max() > best_fit:
            best, best_fit, stale = pop[fit.argmax()].copy(), fit.max(), 0
        else:
            stale += 1
        history.append(-best_fit)
        if verbose:
            print(f"  generation {gen:>2}: MAE {-best_fit:,.1f}  ({len(cache)} subsets tried)")
        if stale >= patience:
            break

    return GAResult([c for c, keep in zip(X.columns, best) if keep], -best_fit, history, len(cache))
