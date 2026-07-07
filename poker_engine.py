import random
from itertools import combinations

RANKS = '23456789TJQKA'
SUITS = 'CDHS'                       
RANK_VAL = {r: i for i, r in enumerate(RANKS)}
FULL_DECK = [r + s for r in RANKS for s in SUITS]   


def normalize(card: str) -> str:
    card = card.strip().upper()
    if len(card) == 3 and card[:2] == '10':
        card = 'T' + card[2]
    return card


def ev5cardhand(hand):
    if len(hand) != 5:
        raise ValueError(f"ev5cardhand expects exactly 5 cards, got {hand}")

    vals  = sorted([RANK_VAL[c[0]] for c in hand], reverse=True)
    suits = [c[1] for c in hand]

    flush    = len(set(suits)) == 1
    straight = len(set(vals)) == 5 and (max(vals) - min(vals) == 4)

    if set(vals) == {12, 3, 2, 1, 0}:
        straight = True
        vals = [3, 2, 1, 0, -1]        

    counts  = {}
    for v in vals:
        counts[v] = counts.get(v, 0) + 1

    grouped = sorted(counts.keys(),
                     key=lambda v: (counts[v], v), reverse=True)

    cv = sorted(counts.values(), reverse=True) 

    if straight and flush: return (8, vals)
    if cv == [4, 1]:             return (7, grouped)
    if cv == [3, 2]:             return (6, grouped)
    if flush:                 return (5, vals)
    if straight:              return (4, vals)
    if cv == [3, 1, 1]:         return (3, grouped)
    if cv == [2, 2, 1]:         return (2, grouped)
    if cv == [2, 1, 1, 1]:      return (1, grouped)
    return (0, vals)


def best7(cards):
    return max(ev5cardhand(list(h))
               for h in combinations(cards, 5))


def montecarlo(hand: list, river: list,
                       num_opponents: int = 1, iterations: int = 1_000) -> float:
    hand        = [normalize(c) for c in hand]
    river = [normalize(c) for c in river
                       if c.lower() != 'joker']

    known = set(hand + river)
    deck  = [c for c in FULL_DECK if c not in known]

    cardsneed = 5 - len(river)

    wins = ties = 0

    for _ in range(iterations):
        sample   = random.sample(deck, cardsneed + 2 * num_opponents)
        board    = river + sample[:cardsneed]
        rest     = sample[cardsneed:]

        score = best7(hand + board)

        oppscore = []
        for i in range(num_opponents):
            opp_hand = rest[i*2 : i*2+2]
            oppscore.append(best7(opp_hand + board))

        bopp = max(oppscore)

        if score > bopp:
            wins += 1
        elif score == bopp:
            ties += 1

    return (wins + ties * 0.5) / iterations * 100


if __name__ == "__main__":
    hand  = ['AS', 'AH']
    board = ['AD', 'KC', '2H']
    pct   = montecarlo(hand, board, iterations=5_000)
    print(f"Hand: {hand}  Board: {board}  →  Win probability: {pct:.1f}%")