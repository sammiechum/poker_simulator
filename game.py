"""
game.py
PlayerState, GameState, and the betting-round engine.
"""

from poker_engine import (
    Deck, best_hand, HAND_NAMES,
    BOLD, RESET, GREEN, YELLOW, CYAN, RED, DIM
)


# ── Player ─────────────────────────────────────────────────────────────────
class PlayerState:
    def __init__(self, name: str, chips: int = 500, is_human: bool = False):
        self.name      = name
        self.chips     = chips
        self.is_human  = is_human
        self.hole_cards: list = []
        self.current_bet: int = 0
        self.total_bet_this_round: int = 0
        self.folded: bool  = False
        self.all_in: bool  = False
        self.eliminated: bool = False

    def reset_for_round(self):
        self.hole_cards = []
        self.current_bet = 0
        self.total_bet_this_round = 0
        self.folded  = self.eliminated   # eliminated players stay "folded"
        self.all_in  = False

    def reset_bets_for_street(self):
        self.current_bet = 0

    # helpers
    def can_act(self) -> bool:
        return not self.folded and not self.all_in and self.chips > 0


# ── Game state ─────────────────────────────────────────────────────────────
class GameState:
    SMALL_BLIND = 10
    BIG_BLIND   = 25

    def __init__(self, players: list):
        self.players: list          = players
        self.dealer_idx: int        = -1          # incremented at round start
        self.community_cards: list  = []
        self.pot: int               = 0
        self.current_bet: int       = 0
        self.min_raise: int         = self.BIG_BLIND
        self.current_street: str    = 'preflop'
        self.action_log: list       = []
        self.round_num: int         = 0
        self.deck: Deck | None      = None

    # ── logging ──────────────────────────────────────────────────────────
    def log(self, msg: str):
        self.action_log.append(msg)

    # ── round setup ──────────────────────────────────────────────────────
    def start_round(self) -> tuple:
        """
        Deal hole cards, post blinds.
        Returns (sb_idx, bb_idx).
        """
        self.round_num += 1
        self.community_cards = []
        self.pot             = 0
        self.current_bet     = 0
        self.min_raise       = self.BIG_BLIND
        self.action_log      = []
        self.deck            = Deck()
        self.current_street  = 'preflop'

        for p in self.players:
            p.reset_for_round()

        # Rotate dealer among non-eliminated players
        active_indices = [i for i, p in enumerate(self.players) if not p.eliminated]
        n = len(active_indices)

        # find current dealer position in active list
        try:
            cur = active_indices.index(self.dealer_idx % len(self.players))
            next_pos = (cur + 1) % n
        except ValueError:
            next_pos = 0
        self.dealer_idx = active_indices[next_pos]

        sb_idx = active_indices[(next_pos + 1) % n]
        bb_idx = active_indices[(next_pos + 2) % n]

        # Post small blind
        sb = self.players[sb_idx]
        sb_amt = min(self.SMALL_BLIND, sb.chips)
        sb.chips -= sb_amt
        sb.current_bet = sb_amt
        sb.total_bet_this_round = sb_amt
        self.pot += sb_amt
        if sb.chips == 0:
            sb.all_in = True

        # Post big blind
        bb = self.players[bb_idx]
        bb_amt = min(self.BIG_BLIND, bb.chips)
        bb.chips -= bb_amt
        bb.current_bet = bb_amt
        bb.total_bet_this_round = bb_amt
        self.pot += bb_amt
        if bb.chips == 0:
            bb.all_in = True
        self.current_bet = bb_amt

        self.log(f"{sb.name} posts small blind: {sb_amt}")
        self.log(f"{bb.name} posts big blind:   {bb_amt}")

        # Deal 2 hole cards to each non-eliminated player
        for p in self.players:
            if not p.eliminated:
                p.hole_cards = self.deck.deal(2)

        return sb_idx, bb_idx

    # ── community cards ───────────────────────────────────────────────────
    def deal_community(self) -> list:
        transitions = {
            'preflop': ('flop',  3),
            'flop':    ('turn',  1),
            'turn':    ('river', 1),
        }
        if self.current_street not in transitions:
            return []
        next_street, n = transitions[self.current_street]
        self.current_street = next_street
        cards = self.deck.deal(n)
        self.community_cards.extend(cards)
        return cards

    def reset_bets_for_street(self):
        self.current_bet = 0
        for p in self.players:
            p.reset_bets_for_street()

    # ── queries ───────────────────────────────────────────────────────────
    def non_folded(self) -> list:
        return [p for p in self.players if not p.folded]

    def can_act_players(self) -> list:
        return [p for p in self.players if p.can_act()]

    # ── action application ────────────────────────────────────────────────
    def apply_action(self, player: PlayerState, action: str, amount: int = 0):
        if action == 'fold':
            player.folded = True
            self.log(f"{BOLD}{player.name}{RESET} folds")

        elif action == 'check':
            self.log(f"{BOLD}{player.name}{RESET} checks")

        elif action == 'call':
            to_call = min(self.current_bet - player.current_bet, player.chips)
            player.chips -= to_call
            player.current_bet += to_call
            player.total_bet_this_round += to_call
            self.pot += to_call
            if player.chips == 0:
                player.all_in = True
                self.log(f"{BOLD}{player.name}{RESET} calls {to_call} {RED}(ALL-IN){RESET}")
            else:
                self.log(f"{BOLD}{player.name}{RESET} calls {to_call}")

        elif action == 'raise':
            # `amount` is the total stack-bet target (raise_to value)
            raise_to     = min(amount, player.chips + player.current_bet)
            to_put_in    = raise_to - player.current_bet
            to_put_in    = max(0, min(to_put_in, player.chips))
            player.chips -= to_put_in
            player.current_bet += to_put_in
            player.total_bet_this_round += to_put_in
            self.pot += to_put_in
            self.current_bet = player.current_bet
            if player.chips == 0:
                player.all_in = True
                self.log(f"{BOLD}{player.name}{RESET} raises to {player.current_bet} {RED}(ALL-IN){RESET}")
            else:
                self.log(f"{BOLD}{player.name}{RESET} raises to {player.current_bet}")

    # ── winner determination ──────────────────────────────────────────────
    def determine_winners(self) -> list:
        """
        Returns list of (PlayerState, chips_won, hand_score_or_None).
        Handles split pots but not true side-pot accounting.
        """
        survivors = self.non_folded()
        if len(survivors) == 1:
            return [(survivors[0], self.pot, None)]

        scored = [(p, best_hand(p.hole_cards, self.community_cards))
                  for p in survivors]
        top_score = max(s for _, s in scored)
        winners   = [(p, s) for p, s in scored if s == top_score]

        share     = self.pot // len(winners)
        remainder = self.pot % len(winners)
        return [(p, share + (1 if i < remainder else 0), s)
                for i, (p, s) in enumerate(winners)]

    def award_winners(self, winners: list):
        for p, amount, _ in winners:
            p.chips += amount


# ── betting round engine ───────────────────────────────────────────────────
def run_betting_round(game_state: GameState,
                      players_dict: dict,
                      start_idx: int | None = None,
                      display_fn=None):
    """
    Execute one street of betting.

    Parameters
    ----------
    game_state   : current GameState
    players_dict : { player_name -> AI object (or None for human) }
    start_idx    : index into game_state.players of first actor
    display_fn   : callable(game_state) that refreshes the screen
    """
    n   = len(game_state.players)
    all_idx = [i for i, p in enumerate(game_state.players) if not p.eliminated]

    if start_idx is None:
        # Post-flop: left of dealer
        dealer_pos = all_idx.index(game_state.dealer_idx) if game_state.dealer_idx in all_idx else 0
        start_idx  = all_idx[(dealer_pos + 1) % len(all_idx)]

    # Players who have "closed" action at the current bet level.
    # Pre-flop BB is NOT in closed set so they get their option.
    closed: set = set()
    current_idx = start_idx
    safety = 0

    while safety < n * 6:
        safety += 1

        # Gather active (can still bet) players
        active = [i for i, p in enumerate(game_state.players) if p.can_act()]
        if len(active) <= 1:
            break

        # Round is done when every active player has acted AND matched the bet
        all_matched = all(
            game_state.players[i].current_bet == game_state.current_bet
            for i in active
        )
        if all_matched and active and all(i in closed for i in active):
            break

        player = game_state.players[current_idx]

        # Skip non-acting players
        if not player.can_act():
            current_idx = (current_idx + 1) % n
            continue

        to_call = game_state.current_bet - player.current_bet

        # Skip if matched and already closed
        if to_call == 0 and current_idx in closed:
            current_idx = (current_idx + 1) % n
            continue

        # Build valid actions
        valid_actions = []
        if to_call == 0:
            valid_actions.append(('check', 0))
        else:
            valid_actions.append(('fold', 0))
            if player.chips >= to_call:
                valid_actions.append(('call', to_call))
        if player.chips > to_call:
            valid_actions.append(('raise', 0))

        # Refresh display before asking for action
        if display_fn:
            display_fn(game_state)

        # Get action
        if player.is_human:
            from main import get_human_action
            action, amount = get_human_action(player, game_state)
        else:
            ai = players_dict.get(player.name)
            (action, amount), description = ai.decide(game_state, valid_actions)
            from main import display_ai_thinking
            display_ai_thinking(player.name, description)

        # Apply
        game_state.apply_action(player, action, amount)

        if action == 'raise':
            # Re-open action for everyone else
            closed = {current_idx}
        else:
            closed.add(current_idx)

        # Notify AI observers of the action
        for name, ai in players_dict.items():
            if name != player.name and ai is not None and hasattr(ai, 'observe_action'):
                ai.observe_action(player.name, action, game_state)

        current_idx = (current_idx + 1) % n
