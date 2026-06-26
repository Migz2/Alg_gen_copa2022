import json
import random
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bracket_ga import N_GENES, fitness, load_data, random_chromosome
from ga_simple import (
    CROSSOVER_RATE, ELITISM, MUTATION_RATE, POP_SIZE, TOURNAMENT_SIZE,
    crossover, mutate, tournament_selection,
)
from ga_islands import (
    ISLAND_POP_SIZE, MIGRATION_INTERVAL, MIGRATION_SIZE, N_ISLANDS,
    evolve_island, migrate,
)

N_RUNS = 30
N_GENERATIONS = 80
OPTIMUM_FITNESS = 993.8964  # referência: melhor fitness possível encontrado nos testes manuais


def population_diversity(population):
    """Diversidade genética = média, ao longo dos 15 genes, de p*(1-p),
    onde p é a frequência do alelo 1 na população (índice de Gini por loco).
    Vale 0 quando a população é idêntica em todos os genes e até 0.25 quando
    cada gene está 50/50 dividido (máxima diversidade possível por loco)."""
    arr = np.array(population)
    p = arr.mean(axis=0)
    return float(np.mean(p * (1 - p)))


def run_simple_once(strength, tree, seed):
    random.seed(seed)
    population = [random_chromosome() for _ in range(POP_SIZE)]
    best_fitness = -float("inf")
    history_best, history_diversity = [], []

    start = time.perf_counter()
    for _ in range(N_GENERATIONS):
        fitnesses = [fitness(ind, strength, tree) for ind in population]
        gen_best = max(fitnesses)
        best_fitness = max(best_fitness, gen_best)
        history_best.append(best_fitness)
        history_diversity.append(population_diversity(population))

        ranked = sorted(zip(population, fitnesses), key=lambda p: p[1], reverse=True)
        new_population = [ind[:] for ind, _ in ranked[:ELITISM]]
        while len(new_population) < POP_SIZE:
            pa = tournament_selection(population, fitnesses)
            pb = tournament_selection(population, fitnesses)
            ca, cb = crossover(pa, pb)
            new_population.append(mutate(ca))
            if len(new_population) < POP_SIZE:
                new_population.append(mutate(cb))
        population = new_population
    elapsed = time.perf_counter() - start

    return {"best_fitness": best_fitness, "history_best": history_best,
            "history_diversity": history_diversity, "elapsed": elapsed}


def run_islands_once(strength, tree, seed):
    random.seed(seed)
    import ga_islands
    ga_islands.GLOBAL_STRENGTH, ga_islands.GLOBAL_TREE = strength, tree

    islands = [[random_chromosome() for _ in range(ISLAND_POP_SIZE)] for _ in range(N_ISLANDS)]
    best_fitness = -float("inf")
    history_best, history_diversity = [], []

    start = time.perf_counter()
    for generation in range(N_GENERATIONS):
        for i in range(N_ISLANDS):
            islands[i], (_, gen_best_fit) = evolve_island(islands[i], strength, tree)
            best_fitness = max(best_fitness, gen_best_fit)
        if generation > 0 and generation % MIGRATION_INTERVAL == 0:
            migrate(islands)

        history_best.append(best_fitness)
        all_individuals = [ind for island in islands for ind in island]
        history_diversity.append(population_diversity(all_individuals))
    elapsed = time.perf_counter() - start

    return {"best_fitness": best_fitness, "history_best": history_best,
            "history_diversity": history_diversity, "elapsed": elapsed}


def convergence_generation(history_best, threshold=OPTIMUM_FITNESS - 1e-3):
    for gen, value in enumerate(history_best):
        if value >= threshold:
            return gen
    return None  # não convergiu ao ótimo dentro de N_GENERATIONS


def summarize(runs):
    finals = [r["best_fitness"] for r in runs]
    times = [r["elapsed"] for r in runs]
    convs = [convergence_generation(r["history_best"]) for r in runs]
    convs_ok = [c for c in convs if c is not None]
    return {
        "n_runs": len(runs),
        "final_fitness_mean": float(np.mean(finals)),
        "final_fitness_std": float(np.std(finals)),
        "final_fitness_min": float(np.min(finals)),
        "final_fitness_max": float(np.max(finals)),
        "hit_optimum_rate": len(convs_ok) / len(runs),
        "convergence_gen_mean": float(np.mean(convs_ok)) if convs_ok else None,
        "convergence_gen_std": float(np.std(convs_ok)) if convs_ok else None,
        "time_mean_s": float(np.mean(times)),
        "time_std_s": float(np.std(times)),
    }


def main():
    strength, tree = load_data()

    print(f"Rodando {N_RUNS} execuções do GA tradicional...")
    simple_runs = [run_simple_once(strength, tree, seed=s) for s in range(N_RUNS)]

    print(f"Rodando {N_RUNS} execuções do GA com ilhas...")
    island_runs = [run_islands_once(strength, tree, seed=s) for s in range(N_RUNS)]

    results = {
        "params": {
            "N_RUNS": N_RUNS, "N_GENERATIONS": N_GENERATIONS,
            "simple": {"POP_SIZE": POP_SIZE, "CROSSOVER_RATE": CROSSOVER_RATE,
                       "MUTATION_RATE": MUTATION_RATE, "TOURNAMENT_SIZE": TOURNAMENT_SIZE,
                       "ELITISM": ELITISM},
            "islands": {"N_ISLANDS": N_ISLANDS, "ISLAND_POP_SIZE": ISLAND_POP_SIZE,
                        "MIGRATION_INTERVAL": MIGRATION_INTERVAL, "MIGRATION_SIZE": MIGRATION_SIZE},
        },
        "simple_summary": summarize(simple_runs),
        "islands_summary": summarize(island_runs),
    }
    with open("experiment_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(json.dumps(results, indent=2, ensure_ascii=False))

    make_plots(simple_runs, island_runs)


def make_plots(simple_runs, island_runs):
    gens = np.arange(N_GENERATIONS)

    def stack(runs, key):
        return np.array([r[key] for r in runs])

    simple_best = stack(simple_runs, "history_best")
    island_best = stack(island_runs, "history_best")
    simple_div = stack(simple_runs, "history_diversity")
    island_div = stack(island_runs, "history_diversity")

    plt.figure(figsize=(7, 4.5))
    for data, label, color in [(simple_best, "GA tradicional", "tab:blue"),
                                (island_best, "GA com ilhas", "tab:orange")]:
        mean = data.mean(axis=0)
        std = data.std(axis=0)
        plt.plot(gens, mean, label=label, color=color)
        plt.fill_between(gens, mean - std, mean + std, alpha=0.2, color=color)
    plt.xlabel("Geração")
    plt.ylabel("Melhor fitness (média ± desvio padrão)")
    plt.title(f"Evolução do fitness ao longo das gerações ({N_RUNS} execuções)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("plot_fitness_evolution.png", dpi=150)
    plt.close()


    plt.figure(figsize=(7, 4.5))
    for data, label, color in [(simple_div, "GA tradicional", "tab:blue"),
                                (island_div, "GA com ilhas", "tab:orange")]:
        mean = data.mean(axis=0)
        plt.plot(gens, mean, label=label, color=color)
    plt.xlabel("Geração")
    plt.ylabel("Diversidade genética média (p·(1-p) por loco)")
    plt.title("Evolução da diversidade genética da população")
    plt.legend()
    plt.tight_layout()
    plt.savefig("plot_diversity_evolution.png", dpi=150)
    plt.close()


    plt.figure(figsize=(5, 4.5))
    final_simple = simple_best[:, -1]
    final_island = island_best[:, -1]
    plt.boxplot([final_simple, final_island], tick_labels=["GA tradicional", "GA com ilhas"])
    plt.ylabel("Melhor fitness final")
    plt.title(f"Distribuição do fitness final ({N_RUNS} execuções)")
    plt.tight_layout()
    plt.savefig("plot_final_fitness_boxplot.png", dpi=150)
    plt.close()


    conv_simple = [convergence_generation(r["history_best"]) for r in simple_runs]
    conv_island = [convergence_generation(r["history_best"]) for r in island_runs]
    conv_simple = [c for c in conv_simple if c is not None]
    conv_island = [c for c in conv_island if c is not None]
    plt.figure(figsize=(6, 4.5))
    bins = np.arange(0, N_GENERATIONS + 2, 2)
    plt.hist(conv_simple, bins=bins, alpha=0.6, label="GA tradicional", color="tab:blue")
    plt.hist(conv_island, bins=bins, alpha=0.6, label="GA com ilhas", color="tab:orange")
    plt.xlabel("Geração em que o ótimo foi alcançado")
    plt.ylabel("Nº de execuções")
    plt.title("Velocidade de convergência ao ótimo")
    plt.legend()
    plt.tight_layout()
    plt.savefig("plot_convergence_histogram.png", dpi=150)
    plt.close()

    print("Gráficos salvos: plot_fitness_evolution.png, plot_diversity_evolution.png, "
          "plot_final_fitness_boxplot.png, plot_convergence_histogram.png")


if __name__ == "__main__":
    main()
