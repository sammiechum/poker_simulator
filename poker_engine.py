"""
poker_engine.py
Card, Deck, and hand evaluation for the Bayesian Poker simulation.
"""

import random
from collections import Counter
from itertools import combinations
from enum import IntEnum

# ── ANSI colours ─────────────────────────────────────────────────────────────
RED    = '\033[91m'
BLUE   = '\033[94m'
GREEN  = '\033[92m'
YELLOW = '\033[93m'
CYAN   = '\033[96m'
BOLD   = '\033[1m'
DIM    = '\033[2m'
RESET  = '\033[0m'

# ── Card constants ────────────────────────────────────────────────────────────
SUITS        = ['Hearts', 'Diamonds', 'Clubs', 'Spades']
SUIT_SYMBOLS = {'Hearts': '♥', 'Diamonds': '♦', 'Clubs': '♣', 'Spades': '♠'}
SUIT_COLORS  = {'Hearts': RED, 'Diamonds': RED, 'Clubs': BLUE, 'Spades': BLUE}
RANK_SYMBOLS = {2:'2', 3:'3', 4:'4', 5:'5', 6:'6', 7:'7',
                8:'8', 9:'9', 10:'T', 11:'J', 12:'Q', 13:'K', 14:'A'}


class Card:
    def __init__(self, rank: int, suit: str):
        self.rank = rank   # 2–14
        self.suit = suit

    def __repr__(self):
        color = SUIT_COLORS[self.suit]
        return f"{color}{RANK_SYMBOLS[self.rank]}{SUIT_SYMBOLS[self.suit]}{RESET}"

    def plain(self):
        """No colour codes – useful for logging."""
        return f"{RANK_SYMBOLS[self.rank]}{SUIT_SYMBOLS[self.suit]}"

    def __eq__(self, other):
        return isinstance(other, Card) and self.rank == other.rank and self.suit == other.suit

    def __hash__(self):
        return hash((self.rank, self.suit))


class Deck:
    def __init__(self):
        self.cards = [Card(r, s) for s in SUITS for r in range(2, 15)]
        random.shuffle(self.cards)

    def deal(self, n: int = 1):
        dealt, self.cards = self.cards[:n], self.cards[n:]
        return dealt


# ── Hand evaluation ───────────────────────────────────────────────────────────
class HandRank(IntEnum):
    HIGH_CARD       = 1
    ONE_PAIR        = 2
    TWO_PAIR        = 3
    THREE_OF_A_KIND = 4
    STRAIGHT        = 5
    FLUSH           = 6
    FULL_HOUSE      = 7
    FOUR_OF_A_KIND  = 8
    STRAIGHT_FLUSH  = 9
    ROYAL_FLUSH     = 10


HAND_NAMES = {
    HandRank.HIGH_CARD:       "High Card",
    HandRank.ONE_PAIR:        "One Pair",
    HandRank.TWO_PAIR:        "Two Pair",
    HandRank.THREE_OF_A_KIND: "Three of a Kind",
    HandRank.STRAIGHT:        "Straight",
    HandRank.FLUSH:           "Flush",
    HandRank.FULL_HOUSE:      "Full House",
    HandRank.FOUR_OF_A_KIND:  "Four of a Kind",
    HandRank.STRAIGHT_FLUSH:  "Straight Flush",
    HandRank.ROYAL_FLUSH:     "Royal Flush",
}


def _evaluate_five(cards) -> tuple:
    """Return (HandRank, tiebreaker_list) for exactly 5 cards."""
    ranks = sorted([c.rank for c in cards], reverse=True)
    suits = [c.suit for c in cards]
    is_flush = len(set(suits)) == 1

    # Detect straight (including A-2-3-4-5 wheel)
    unique = sorted(set(ranks), reverse=True)
    is_straight = False
    straight_high = 0
    if len(unique) == 5:
        if unique[0] - unique[4] == 4:
            is_straight = True
            straight_high = unique[0]
        elif set(unique) == {14, 2, 3, 4, 5}:
            is_straight = True
            straight_high = 5
            ranks = [5, 4, 3, 2, 1]

    cnt = Counter(ranks)
    groups = sorted(cnt.items(), key=lambda x: (x[1], x[0]), reverse=True)
    by_freq = [r for r, _ in groups]
    freq    = [v for _, v in groups]

    if is_flush and is_straight:
        if straight_high == 14 and not (set(ranks) == {5, 4, 3, 2, 1}):
            return (HandRank.ROYAL_FLUSH, ranks)
        return (HandRank.STRAIGHT_FLUSH, [straight_high])

    if freq[0] == 4:
        return (HandRank.FOUR_OF_A_KIND, by_freq)
    if freq[0] == 3 and freq[1] == 2:
        return (HandRank.FULL_HOUSE, by_freq)
    if is_flush:
        return (HandRank.FLUSH, ranks)
    if is_straight:
        return (HandRank.STRAIGHT, [straight_high])
    if freq[0] == 3:
        return (HandRank.THREE_OF_A_KIND, by_freq)
    if freq[0] == 2 and freq[1] == 2:
        return (HandRank.TWO_PAIR, by_freq)
    if freq[0] == 2:
        return (HandRank.ONE_PAIR, by_freq)
    return (HandRank.HIGH_CARD, ranks)


def best_hand(hole_cards, community_cards) -> tuple:
    """Best 5-card hand from hole + community (5–7 cards total)."""
    all_cards = hole_cards + community_cards
    if len(all_cards) < 5:
        # Pad to 5 with dummy low cards – should not happen in normal play
        pad = [Card(2, 'Clubs')] * (5 - len(all_cards))
        return _evaluate_five(all_cards + pad)
    return max(_evaluate_five(list(c)) for c in combinations(all_cards, 5))


def hand_strength_mc(hole_cards, community_cards,
                     num_opponents: int = 3, sims: int = 300) -> float:
    """
    Monte Carlo estimate of win probability for hole_cards
    against `num_opponents` random hands, given current community cards.
    Returns a float in [0, 1].
    """
    known = {(c.rank, c.suit) for c in hole_cards + community_cards}
    deck  = [Card(r, s) for s in SUITS for r in range(2, 15)
             if (r, s) not in known]
    needed = 5 - len(community_cards)
    wins = 0

    for _ in range(sims):
        random.shuffle(deck)
        idx = 0
        sim_comm = community_cards + deck[idx: idx + needed]
        idx += needed
        my_score = best_hand(hole_cards, sim_comm)
        beaten = False
        for _ in range(num_opponents):
            opp = deck[idx: idx + 2]
            idx += 2
            if len(opp) < 2:
                break
            if best_hand(opp, sim_comm) > my_score:
                beaten = True
                break
        if not beaten:
            wins += 1

    return wins / sims
