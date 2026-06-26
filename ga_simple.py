import random

from bracket_ga import N_GENES, describe, fitness, load_data, random_chromosome

POP_SIZE = 100
N_GENERATIONS = 200
CROSSOVER_RATE = 0.8
MUTATION_RATE = 0.05
TOURNAMENT_SIZE = 3
ELITISM = 2



def tournament_selection(population, fitnesses):
    best = None
    best_fit = -float("inf")
    for _ in range(TOURNAMENT_SIZE):
        idx = random.randrange(len(population))
        if fitnesses[idx] > best_fit:
            best_fit = fitnesses[idx]
            best = population[idx]
    return best


def crossover(parent_a, parent_b):
    if random.random() > CROSSOVER_RATE:
        return parent_a[:], parent_b[:]
    point = random.randint(1, N_GENES - 1)
    child_a = parent_a[:point] + parent_b[point:]
    child_b = parent_b[:point] + parent_a[point:]
    return child_a, child_b



def mutate(chromosome):
    return [
        gene if random.random() > MUTATION_RATE else 1 - gene
        for gene in chromosome
    ]


def run_ga(strength, tree):
    population = [random_chromosome() for _ in range(POP_SIZE)]
    best_chromosome, best_fitness = None, -float("inf")

    for generation in range(N_GENERATIONS):
        fitnesses = [fitness(ind, strength, tree) for ind in population]

        gen_best_idx = max(range(POP_SIZE), key=lambda i: fitnesses[i])
        if fitnesses[gen_best_idx] > best_fitness:
            best_fitness = fitnesses[gen_best_idx]
            best_chromosome = population[gen_best_idx][:]

        if generation % 20 == 0 or generation == N_GENERATIONS - 1:
            print(f"Geração {generation:4d} | melhor fitness = {best_fitness:.4f}")

        ranked = sorted(zip(population, fitnesses), key=lambda p: p[1], reverse=True)
        new_population = [ind[:] for ind, _ in ranked[:ELITISM]]

        while len(new_population) < POP_SIZE:
            parent_a = tournament_selection(population, fitnesses)
            parent_b = tournament_selection(population, fitnesses)
            child_a, child_b = crossover(parent_a, parent_b)
            new_population.append(mutate(child_a))
            if len(new_population) < POP_SIZE:
                new_population.append(mutate(child_b))

        population = new_population

    return best_chromosome, best_fitness


def main():
    strength, tree = load_data()
    best_chromosome, best_fitness = run_ga(strength, tree)
    print("\n=== Melhor caminho encontrado ===")
    print(describe(best_chromosome, strength, tree))
    print(f"fitness final: {best_fitness:.4f}")


if __name__ == "__main__":
    main()
