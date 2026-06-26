from bracket_ga import describe, fitness, load_data, random_chromosome
from ga_simple import crossover, mutate, tournament_selection

N_ISLANDS = 4
ISLAND_POP_SIZE = 30
N_GENERATIONS = 200
MIGRATION_INTERVAL = 10  # gerações entre migrações
MIGRATION_SIZE = 2  # nº de indivíduos que migram a cada evento
ELITISM = 2


def evolve_island(population, strength, tree):
    fitnesses = [fitness(ind, strength, tree) for ind in population]
    ranked = sorted(zip(population, fitnesses), key=lambda p: p[1], reverse=True)
    new_population = [ind[:] for ind, _ in ranked[:ELITISM]]

    while len(new_population) < len(population):
        parent_a = tournament_selection(population, fitnesses)
        parent_b = tournament_selection(population, fitnesses)
        child_a, child_b = crossover(parent_a, parent_b)
        new_population.append(mutate(child_a))
        if len(new_population) < len(population):
            new_population.append(mutate(child_b))

    return new_population, ranked[0]  # melhor (cromossomo, fitness) antes da evolução


def migrate(islands):
    """Migração com topologia de anel (ilha i -> ilha i+1, ciclicamente).

    Critério de escolha dos migrantes: os MIGRATION_SIZE melhores indivíduos
    (elitismo) de cada ilha são copiados para a ilha vizinha, substituindo lá
    os MIGRATION_SIZE piores indivíduos. Isso injeta material genético "bom"
    nas ilhas vizinhas sem destruir o que elas já desenvolveram.
    """
    n = len(islands)
    bests = []
    for island in islands:
        fitnesses = [fitness(ind, GLOBAL_STRENGTH, GLOBAL_TREE) for ind in island]
        ranked = sorted(zip(island, fitnesses), key=lambda p: p[1], reverse=True)
        bests.append([ind[:] for ind, _ in ranked[:MIGRATION_SIZE]])

    for i, island in enumerate(islands):
        fitnesses = [fitness(ind, GLOBAL_STRENGTH, GLOBAL_TREE) for ind in island]
        ranked = sorted(zip(island, fitnesses), key=lambda p: p[1])  # piores primeiro
        worst_individuals = [ind for ind, _ in ranked[:MIGRATION_SIZE]]
        incoming = bests[(i - 1) % n]  # recebe os melhores da ilha anterior do anel
        for worst_ind, newcomer in zip(worst_individuals, incoming):
            island[island.index(worst_ind)] = newcomer[:]


def run_ga(strength, tree):
    global GLOBAL_STRENGTH, GLOBAL_TREE
    GLOBAL_STRENGTH, GLOBAL_TREE = strength, tree

    islands = [
        [random_chromosome() for _ in range(ISLAND_POP_SIZE)]
        for _ in range(N_ISLANDS)
    ]
    best_chromosome, best_fitness = None, -float("inf")

    for generation in range(N_GENERATIONS):
        for i in range(N_ISLANDS):
            islands[i], (gen_best_chrom, gen_best_fit) = evolve_island(islands[i], strength, tree)
            if gen_best_fit > best_fitness:
                best_fitness = gen_best_fit
                best_chromosome = gen_best_chrom[:]

        if generation > 0 and generation % MIGRATION_INTERVAL == 0:
            migrate(islands)

        if generation % 20 == 0 or generation == N_GENERATIONS - 1:
            print(f"Geração {generation:4d} | melhor fitness global = {best_fitness:.4f}")

    return best_chromosome, best_fitness


def main():
    strength, tree = load_data()
    best_chromosome, best_fitness = run_ga(strength, tree)
    print("\n=== Melhor caminho encontrado (ilhas) ===")
    print(describe(best_chromosome, strength, tree))
    print(f"fitness final: {best_fitness:.4f}")


if __name__ == "__main__":
    main()
