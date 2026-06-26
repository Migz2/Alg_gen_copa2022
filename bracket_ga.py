import json
import math
import random

import pandas as pd

BRAZIL = "BRAZIL"
N_GENES = 15  # 8 oitavas + 4 quartas + 2 semis + 1 final
CHAMPION_BONUS = 1000.0


def load_data(strength_path="team_strength.csv", tree_path="bracket_tree.json"):
    strength_df = pd.read_csv(strength_path, index_col=0)
    strength = strength_df["strength_0_1"].to_dict()
    with open(tree_path, encoding="utf-8") as f:
        tree = json.load(f)
    tree["round_of_16"] = [tuple(pair) for pair in tree["round_of_16"]]
    tree["quarter_final_links"] = [tuple(p) for p in tree["quarter_final_links"]]
    tree["semi_final_links"] = [tuple(p) for p in tree["semi_final_links"]]
    tree["final_link"] = tuple(tree["final_link"])
    return strength, tree


def win_log_prob(strength, team_a, team_b, winner):
    """log P(winner vence) via sigmoide da diferença de strength_0_1."""
    diff = strength[team_a] - strength[team_b]
    if winner == team_b:
        diff = -diff
    p = 1.0 / (1.0 + math.exp(-4.0 * diff))  # fator 4: separa bem 0..1
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p)


def decode(chromosome, strength, tree):
    """Aplica os 15 genes à árvore. Retorna (resultado_por_fase, log_prob_total)."""
    genes = iter(chromosome)
    log_prob = 0.0

    def play(team_a, team_b):
        nonlocal log_prob
        gene = next(genes)
        winner = team_b if gene else team_a
        log_prob += win_log_prob(strength, team_a, team_b, winner)
        return winner

    r16_winners = [play(a, b) for a, b in tree["round_of_16"]]
    qf_pairs = [(r16_winners[i], r16_winners[j]) for i, j in tree["quarter_final_links"]]
    qf_winners = [play(a, b) for a, b in qf_pairs]
    sf_pairs = [(qf_winners[i], qf_winners[j]) for i, j in tree["semi_final_links"]]
    sf_winners = [play(a, b) for a, b in sf_pairs]
    i, j = tree["final_link"]
    champion = play(sf_winners[i], sf_winners[j])

    result = {
        "r16_winners": r16_winners,
        "qf_winners": qf_winners,
        "sf_winners": sf_winners,
        "champion": champion,
    }
    return result, log_prob


def fitness(chromosome, strength, tree):
    result, log_prob = decode(chromosome, strength, tree)
    score = log_prob
    if result["champion"] == BRAZIL:
        score += CHAMPION_BONUS
    return score


def random_chromosome():
    return [random.randint(0, 1) for _ in range(N_GENES)]


def describe(chromosome, strength, tree):
    result, log_prob = decode(chromosome, strength, tree)
    lines = [
        f"Campeão: {result['champion']}",
        f"Oitavas -> {result['r16_winners']}",
        f"Quartas -> {result['qf_winners']}",
        f"Semis   -> {result['sf_winners']}",
        f"log-probabilidade do caminho: {log_prob:.4f}  (prob. ~ {math.exp(log_prob):.6f})",
    ]
    return "\n".join(lines)
