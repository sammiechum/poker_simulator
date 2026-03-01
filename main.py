"""
main.py
Terminal UI and game loop for the Bayesian Poker simulation.

Run with:  python main.py
"""

import os
import sys
import time

from poker_engine import (
    BOLD, RESET, GREEN, YELLOW, CYAN, RED, DIM, BLUE,
    HAND_NAMES, best_hand
)
from game import PlayerState, GameState, run_betting_round
from ai_players import CFRPlayer, BayesianBBRPlayer, BayesianMAPPlayer


# ─────────────────────────────────────────────────────────────────────────────
# Display helpers
# ─────────────────────────────────────────────────────────────────────────────
def clear():
    os.system('cls' if os.name == 'nt' else 'clear')


def hline(char='─', width=62):
    return char * width


def display_header():
    print(f"{BOLD}{CYAN}")
    print("╔" + "═" * 60 + "╗")
    print("║{:^60}║".format("  ♠  BAYESIAN POKER SIMULATION  ♥  "))
    print("║{:^60}║".format("CFR  •  Bayesian Best Response  •  Bayesian MAP"))
    print("╚" + "═" * 60 + "╝")
    print(RESET)


def display_players(game_state: GameState, show_cards: bool = False):
    print(f"{BOLD}Players{RESET}")
    print(hline())
    for i, p in enumerate(game_state.players):
        if p.eliminated:
            status = f"{DIM}[OUT]{RESET}"
        elif p.folded:
            status = f"{RED}[FOLDED]{RESET}"
        elif p.all_in:
            status = f"{YELLOW}[ALL-IN]{RESET}"
        elif i == game_state.dealer_idx:
            status = f"{CYAN}[DEALER]{RESET}"
        else:
            status = ""

        # Cards
        if show_cards and p.hole_cards and not p.eliminated:
            cards_str = " ".join(str(c) for c in p.hole_cards)
        elif p.is_human and p.hole_cards:
            cards_str = " ".join(str(c) for c in p.hole_cards)
        elif p.hole_cards and not p.folded and not p.eliminated:
            cards_str = "🂠 🂠"
        else:
            cards_str = "  ─ ─"

        bet_s = f"  bet:{YELLOW}{p.current_bet:>4}{RESET}" if p.current_bet > 0 else ""
        chips_color = GREEN if p.chips > 200 else YELLOW if p.chips > 75 else RED
        print(f"  {BOLD}{p.name:<16}{RESET}"
              f"  chips:{chips_color}{p.chips:>5}{RESET}"
              f"  {cards_str}{bet_s}  {status}")
    print()


def display_community(game_state: GameState):
    street = game_state.current_street.upper()
    if game_state.community_cards:
        cards_str = "   ".join(str(c) for c in game_state.community_cards)
        print(f"{BOLD}Community  [{street}]:{RESET}  {cards_str}")
    else:
        print(f"{BOLD}Community  [PRE-FLOP]:{RESET}  (no cards yet)")
    print()


def display_pot(game_state: GameState):
    print(f"  {BOLD}Pot:{RESET} {YELLOW}{game_state.pot:>5}{RESET}   "
          f"{BOLD}Current bet:{RESET} {game_state.current_bet}")
    print()


def display_action_log(game_state: GameState):
    if not game_state.action_log:
        return
    print(f"{BOLD}Action log:{RESET}")
    for entry in game_state.action_log[-12:]:
        print(f"  {entry}")
    print()


def display_ai_thinking(player_name: str, description: str):
    print(f"\n{BOLD}{CYAN}[{player_name}] reasoning:{RESET}")
    for line in description.split('\n'):
        print(f"  {DIM}{line}{RESET}")
    time.sleep(1.0)


def display_round_result(winners, game_state: GameState):
    print(f"\n{BOLD}{YELLOW}" + "═" * 62 + RESET)
    print(f"{BOLD}{YELLOW}  SHOWDOWN{RESET}")
    print(f"{BOLD}{YELLOW}" + "─" * 62 + RESET)

    survivors = [p for p in game_state.players if not p.folded and not p.eliminated]
    if len(survivors) > 1:
        print(f"\n{BOLD}Hands revealed:{RESET}")
        for p in survivors:
            score     = best_hand(p.hole_cards, game_state.community_cards)
            hand_name = HAND_NAMES.get(score[0], "Unknown")
            cards_str = " ".join(str(c) for c in p.hole_cards)
            print(f"  {BOLD}{p.name:<16}{RESET}  {cards_str}  →  {YELLOW}{hand_name}{RESET}")

    print(f"\n{BOLD}Result:{RESET}")
    for p, amount, score in winners:
        hand_s = f" with {YELLOW}{HAND_NAMES.get(score[0], '')}{RESET}" if score else ""
        print(f"  {GREEN}{BOLD}{p.name}{RESET} wins "
              f"{YELLOW}{amount}{RESET} chips{hand_s}")

    print(f"\n{BOLD}Chip counts:{RESET}")
    for p in game_state.players:
        bar        = f"{GREEN}{'█' * (p.chips // 25)}{RESET}"
        elim_s     = f"  {RED}(eliminated){RESET}" if p.eliminated else ""
        chips_color = GREEN if p.chips > 200 else YELLOW if p.chips > 75 else RED
        print(f"  {p.name:<16}  {chips_color}{p.chips:>5}{RESET}  {bar}{elim_s}")

    print()
    input(f"{DIM}  Press Enter to continue to the next round…{RESET}")


# ─────────────────────────────────────────────────────────────────────────────
# Human input
# ─────────────────────────────────────────────────────────────────────────────
def get_human_action(player: PlayerState, game_state: GameState) -> tuple:
    to_call = game_state.current_bet - player.current_bet
    print(f"\n{BOLD}{GREEN}Your turn!{RESET}")
    print(f"  Cards : {' '.join(str(c) for c in player.hole_cards)}")
    print(f"  Chips : {player.chips}   |   Pot: {game_state.pot}   |   To call: {to_call}")

    options = []
    if to_call == 0:
        options.append(('k', 'check', 'Check'))
    else:
        options.append(('f', 'fold',  'Fold'))
        if player.chips >= to_call:
            options.append(('c', 'call', f'Call {to_call}'))
    if player.chips > to_call:
        options.append(('r', 'raise', 'Raise'))
    if to_call >= player.chips and to_call > 0:
        options.append(('a', 'call', f'All-in ({player.chips})'))

    print("\n  Options:")
    for key, _, label in options:
        print(f"    [{key}] {label}")

    while True:
        choice = input("\n  Your choice: ").strip().lower()
        for key, action, label in options:
            if choice == key:
                if action == 'raise':
                    min_to  = game_state.current_bet + game_state.BIG_BLIND
                    max_to  = player.chips + player.current_bet
                    print(f"  Raise to (min {min_to} – max {max_to}, or 'a' for all-in):")
                    while True:
                        raw = input("  Amount: ").strip()
                        if raw.lower() == 'a':
                            return ('raise', max_to)
                        try:
                            val = int(raw)
                            if min_to <= val <= max_to:
                                return ('raise', val)
                            print(f"  Enter between {min_to} and {max_to}.")
                        except ValueError:
                            print("  Please enter a number.")
                elif action == 'call':
                    return ('call', min(to_call, player.chips))
                elif action == 'check':
                    return ('check', 0)
                elif action == 'fold':
                    return ('fold', 0)
        print("  Invalid choice – try again.")


# ─────────────────────────────────────────────────────────────────────────────
# Screen refresh callback (passed into run_betting_round)
# ─────────────────────────────────────────────────────────────────────────────
def refresh(game_state: GameState):
    clear()
    display_header()
    display_players(game_state)
    display_community(game_state)
    display_pot(game_state)
    display_action_log(game_state)


# ─────────────────────────────────────────────────────────────────────────────
# One full round of Texas Hold'em
# ─────────────────────────────────────────────────────────────────────────────
def play_round(game_state: GameState, players_dict: dict):
    sb_idx, bb_idx = game_state.start_round()
    n = len(game_state.players)

    # ── Pre-flop ──────────────────────────────────────────────────────────
    all_idx      = [i for i, p in enumerate(game_state.players) if not p.eliminated]
    bb_pos       = all_idx.index(bb_idx) if bb_idx in all_idx else 0
    preflop_start = all_idx[(bb_pos + 1) % len(all_idx)]

    clear()
    display_header()
    print(f"{BOLD}{CYAN}  ── Round {game_state.round_num}  PRE-FLOP ──{RESET}\n")
    display_players(game_state)
    display_community(game_state)
    display_pot(game_state)
    display_action_log(game_state)

    run_betting_round(game_state, players_dict,
                      start_idx=preflop_start, display_fn=refresh)

    if len(game_state.non_folded()) <= 1:
        _finish_round(game_state)
        return

    # ── Flop ──────────────────────────────────────────────────────────────
    game_state.deal_community()
    game_state.reset_bets_for_street()
    clear(); display_header()
    print(f"{BOLD}{CYAN}  ── Round {game_state.round_num}  FLOP ──{RESET}\n")
    display_players(game_state); display_community(game_state)
    display_pot(game_state); display_action_log(game_state)
    input(f"{DIM}  Press Enter to begin flop betting…{RESET}")

    run_betting_round(game_state, players_dict, display_fn=refresh)

    if len(game_state.non_folded()) <= 1:
        _finish_round(game_state)
        return

    # ── Turn ──────────────────────────────────────────────────────────────
    game_state.deal_community()
    game_state.reset_bets_for_street()
    clear(); display_header()
    print(f"{BOLD}{CYAN}  ── Round {game_state.round_num}  TURN ──{RESET}\n")
    display_players(game_state); display_community(game_state)
    display_pot(game_state); display_action_log(game_state)
    input(f"{DIM}  Press Enter to begin turn betting…{RESET}")

    run_betting_round(game_state, players_dict, display_fn=refresh)

    if len(game_state.non_folded()) <= 1:
        _finish_round(game_state)
        return

    # ── River ─────────────────────────────────────────────────────────────
    game_state.deal_community()
    game_state.reset_bets_for_street()
    clear(); display_header()
    print(f"{BOLD}{CYAN}  ── Round {game_state.round_num}  RIVER ──{RESET}\n")
    display_players(game_state); display_community(game_state)
    display_pot(game_state); display_action_log(game_state)
    input(f"{DIM}  Press Enter to begin river betting…{RESET}")

    run_betting_round(game_state, players_dict, display_fn=refresh)

    _finish_round(game_state)


def _finish_round(game_state: GameState):
    winners = game_state.determine_winners()
    game_state.award_winners(winners)

    clear()
    display_header()
    display_players(game_state, show_cards=True)
    display_community(game_state)
    display_pot(game_state)
    display_action_log(game_state)
    display_round_result(winners, game_state)

    # Mark players who have run out of chips
    for p in game_state.players:
        if p.chips == 0 and not p.eliminated:
            p.eliminated = True
            print(f"  {RED}{BOLD}{p.name} is eliminated!{RESET}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    clear()
    display_header()

    print(f"{BOLD}Welcome to Bayesian Poker!{RESET}\n")
    print("You will compete against three AI agents:\n")
    print(f"  {CYAN}{BOLD}CFR-Bot{RESET}  — Counterfactual Regret Minimization")
    print(f"           Builds a mixed strategy via regret-matching, converging")
    print(f"           toward Nash equilibrium over repeated play.\n")
    print(f"  {CYAN}{BOLD}BBR-Bot{RESET}  — Bayesian Best Response")
    print(f"           Maintains Gaussian beliefs about each opponent's hand")
    print(f"           strength and picks the best-response action each street.\n")
    print(f"  {CYAN}{BOLD}MAP-Bot{RESET}  — Bayesian MAP Response")
    print(f"           Uses a Dirichlet model of opponent hand ranges; selects")
    print(f"           the action that maximises EV against MAP estimates.\n")
    print(f"Starting chips: {BOLD}500{RESET} each")
    print(f"Blinds: Small = {BOLD}10{RESET}  |  Big = {BOLD}25{RESET}\n")

    name = input(f"Enter your name [{BOLD}Player{RESET}]: ").strip() or "Player"

    # Build player states
    human_ps = PlayerState(name,      chips=500, is_human=True)
    cfr_ps   = PlayerState("CFR-Bot", chips=500)
    bbr_ps   = PlayerState("BBR-Bot", chips=500)
    map_ps   = PlayerState("MAP-Bot", chips=500)

    players = [human_ps, cfr_ps, bbr_ps, map_ps]
    game    = GameState(players)

    # Build AI agents
    cfr_ai = CFRPlayer(cfr_ps)
    bbr_ai = BayesianBBRPlayer(bbr_ps)
    map_ai = BayesianMAPPlayer(map_ps)

    players_dict = {
        name:      None,
        "CFR-Bot": cfr_ai,
        "BBR-Bot": bbr_ai,
        "MAP-Bot": map_ai,
    }

    input(f"\n{DIM}Press Enter to begin…{RESET}")

    while True:
        active = [p for p in players if not p.eliminated]
        if len(active) <= 1:
            clear()
            display_header()
            if active:
                print(f"\n{BOLD}{YELLOW}GAME OVER!{RESET}")
                print(f"\n{GREEN}{BOLD}{active[0].name}{RESET} wins the whole game!\n")
            else:
                print(f"\n{BOLD}{YELLOW}Game over – no chips remain.{RESET}\n")
            break

        try:
            play_round(game, players_dict)
        except KeyboardInterrupt:
            clear()
            display_header()
            print(f"\n{BOLD}Game interrupted.{RESET}\n")
            print("Final chip counts:")
            for p in sorted(players, key=lambda x: x.chips, reverse=True):
                elim = f"  {RED}(eliminated){RESET}" if p.eliminated else ""
                print(f"  {p.name:<16}  {p.chips}{elim}")
            break

        # Check for newly eliminated players
        for p in players:
            if p.chips == 0 and not p.eliminated:
                p.eliminated = True

        active = [p for p in players if not p.eliminated]
        if len(active) <= 1:
            continue

        cont = input(f"\n{DIM}Play another round? [Y/n]: {RESET}").strip().lower()
        if cont == 'n':
            clear()
            display_header()
            print(f"\n{BOLD}Thanks for playing!{RESET}\n")
            for p in sorted(players, key=lambda x: x.chips, reverse=True):
                elim = f"  {RED}(eliminated){RESET}" if p.eliminated else ""
                print(f"  {p.name:<16}  {p.chips} chips{elim}")
            break


if __name__ == "__main__":
    main()
