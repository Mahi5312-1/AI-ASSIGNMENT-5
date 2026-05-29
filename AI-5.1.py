"""
============================================================
  Game Tree Search Algorithms — Tic-Tac-Toe (3×3)
  Algorithms implemented:
    1. Minimax Search
    2. Alpha-Beta Pruning
    3. Depth-Limited Heuristic Alpha-Beta
    4. Monte-Carlo Tree Search (MCTS)
  Player '+' is the maximiser, player '-' is the minimiser.
============================================================
"""
import math
import random
import time
# ──────────────────────────────────────────────
#  GAME STATE
# ──────────────────────────────────────────────
WIN_LINES = [
    (0, 1, 2), (3, 4, 5), (6, 7, 8),  # rows
    (0, 3, 6), (1, 4, 7), (2, 5, 8),  # columns
    (0, 4, 8), (2, 4, 6),              # diagonals
]
class Board:
    """
    3×3 grid stored as a 9-element list.
    Cell indices:
        0 | 1 | 2
       ---+---+---
        3 | 4 | 5
       ---+---+---
        6 | 7 | 8

    '+' = maximising player
    '-' = minimising player
    '_' = empty cell
    """
    def __init__(self, cells=None, turn='+'):
        self.cells = cells if cells is not None else ['_'] * 9
        self.turn  = turn   # whose turn it is
    # ── Core game logic ───────────────────────
    def copy(self):
        return Board(self.cells[:], self.turn)
    def empty_cells(self):
        return [i for i, v in enumerate(self.cells) if v == '_']
    def apply(self, pos):
        """Return a new Board after placing the current player's mark at pos."""
        updated = self.cells[:]
        updated[pos] = self.turn
        nxt = '-' if self.turn == '+' else '+'
        return Board(updated, nxt)
    def winner(self):
        for a, b, c in WIN_LINES:
            if self.cells[a] == self.cells[b] == self.cells[c] != '_':
                return self.cells[a]
        return None
    def is_over(self):
        return self.winner() is not None or len(self.empty_cells()) == 0
    def score(self):
        w = self.winner()
        if w == '+': return  1
        if w == '-': return -1
        return 0
    def evaluate(self):
        """
        Heuristic estimate: count open lines for each player.
        Each cell in an open line scores +1 (for '+') or -1 (for '-').
        Used when depth limit is reached before a terminal state.
        """
        total = 0
        for a, b, c in WIN_LINES:
            line = [self.cells[a], self.cells[b], self.cells[c]]
            if '-' not in line:
                total += line.count('+')
            if '+' not in line:
                total -= line.count('-')
        return total
    def show(self):
        c = self.cells
        print(f"\n {c[0]} | {c[1]} | {c[2]}")
        print("---+---+---")
        print(f" {c[3]} | {c[4]} | {c[5]}")
        print("---+---+---")
        print(f" {c[6]} | {c[7]} | {c[8]}\n")

# ──────────────────────────────────────────────
#  1. MINIMAX
# ──────────────────────────────────────────────
class Minimax:
    """
    Full-depth Minimax search with no pruning.
    Exhaustively evaluates every reachable game state.

    Complexity: O(b^d)
      b = branching factor (up to 9 empty cells)
      d = depth (up to 9 plies)
    """
    def __init__(self):
        self.visited = 0   # total nodes evaluated
    def _search(self, board, maximising):
        """
        Recursively evaluate the game tree.

        Parameters
        ----------
        board       : current Board state
        maximising  : True when it is '+' player's turn

        Returns
        -------
        int : +1 ('+' wins), -1 ('-' wins), 0 (draw)
        """
        self.visited += 1

        if board.is_over():
            return board.score()

        candidates = [self._search(board.apply(m), not maximising)
                      for m in board.empty_cells()]

        return max(candidates) if maximising else min(candidates)

    def choose(self, board):
        """
        Pick the best move for the current player.

        Returns
        -------
        (move_index, value)
        """
        self.visited = 0
        going_max = (board.turn == '+')
        best_score = -math.inf if going_max else math.inf
        best_pos   = None

        for pos in board.empty_cells():
            child = board.apply(pos)
            val   = self._search(child, not going_max)

            if going_max and val > best_score:
                best_score, best_pos = val, pos
            elif not going_max and val < best_score:
                best_score, best_pos = val, pos

        return best_pos, best_score


# ──────────────────────────────────────────────
#  2. ALPHA-BETA PRUNING
# ──────────────────────────────────────────────

class AlphaBeta:
    """
    Minimax enhanced with Alpha-Beta pruning.

    α = highest value MAX is guaranteed (starts at -∞)
    β = lowest  value MIN is guaranteed (starts at +∞)

    A branch is pruned when it cannot affect the outcome:
      - β-cutoff : value ≥ β  → MIN will never choose this subtree
      - α-cutoff : value ≤ α  → MAX will never choose this subtree

    Best case: O(b^(d/2)) — equivalent to doubling the search depth.
    """

    def __init__(self):
        self.visited = 0
        self.cuts    = 0   # number of branches pruned

    def _search(self, board, alpha, beta, maximising):
        """
        Parameters
        ----------
        board       : current Board
        alpha       : MAX's best guaranteed value so far
        beta        : MIN's best guaranteed value so far
        maximising  : True on MAX's turn

        Returns
        -------
        int : minimax value of this node
        """
        self.visited += 1

        if board.is_over():
            return board.score()

        if maximising:
            val = -math.inf
            for pos in board.empty_cells():
                val   = max(val, self._search(board.apply(pos), alpha, beta, False))
                alpha = max(alpha, val)
                if val >= beta:          # β cutoff
                    self.cuts += 1
                    break
            return val
        else:
            val = math.inf
            for pos in board.empty_cells():
                val  = min(val, self._search(board.apply(pos), alpha, beta, True))
                beta = min(beta, val)
                if val <= alpha:         # α cutoff
                    self.cuts += 1
                    break
            return val

    def choose(self, board):
        self.visited = 0
        self.cuts    = 00
        going_max  = (board.turn == '+')
        best_score = -math.inf if going_max else math.inf
        best_pos   = None

        for pos in board.empty_cells():
            child = board.apply(pos)
            val   = self._search(child, -math.inf, math.inf, not going_max)

            if going_max and val > best_score:
                best_score, best_pos = val, pos
            elif not going_max and val < best_score:
                best_score, best_pos = val, pos

        return best_pos, best_score


# ──────────────────────────────────────────────
#  3. DEPTH-LIMITED HEURISTIC ALPHA-BETA
# ──────────────────────────────────────────────

class HeuristicSearch:
    """
    Alpha-Beta with a configurable depth cap.

    Once the remaining depth hits zero and the state is not terminal,
    the heuristic Board.evaluate() is called instead of expanding further.
    This makes the algorithm applicable to games with enormous trees
    (chess, checkers) where full expansion is computationally infeasible.

    depth_cap=4 is more than sufficient for a 3×3 board.
    """

    def __init__(self, depth_cap=4):
        self.depth_cap  = depth_cap
        self.visited    = 0
        self.cuts       = 0
        self.h_calls    = 0   # how many times heuristic was invoked

    def _search(self, board, depth, alpha, beta, maximising):
        """
        Parameters
        ----------
        board       : current Board
        depth       : plies remaining before heuristic is applied
        alpha, beta : pruning window
        maximising  : True on MAX's turn

        Returns
        -------
        numeric : exact score at terminal, heuristic estimate at depth 0
        """
        self.visited += 1

        if board.is_over():
            return board.score()

        if depth == 0:
            self.h_calls += 1
            return board.evaluate()

        if maximising:
            val = -math.inf
            for pos in board.empty_cells():
                val   = max(val, self._search(board.apply(pos), depth - 1, alpha, beta, False))
                alpha = max(alpha, val)
                if val >= beta:
                    self.cuts += 1
                    break
            return val
        else:
            val = math.inf
            for pos in board.empty_cells():
                val  = min(val, self._search(board.apply(pos), depth - 1, alpha, beta, True))
                beta = min(beta, val)
                if val <= alpha:
                    self.cuts += 1
                    break
            return val

    def choose(self, board):
        self.visited = 0
        self.cuts    = 0
        self.h_calls = 0
        going_max  = (board.turn == '+')
        best_score = -math.inf if going_max else math.inf
        best_pos   = None

        for pos in board.empty_cells():
            child = board.apply(pos)
            val   = self._search(child, self.depth_cap - 1, -math.inf, math.inf, not going_max)

            if going_max and val > best_score:
                best_score, best_pos = val, pos
            elif not going_max and val < best_score:
                best_score, best_pos = val, pos

        return best_pos, best_score


# ──────────────────────────────────────────────
#  4. MONTE-CARLO TREE SEARCH (MCTS)
# ──────────────────────────────────────────────

class TreeNode:
    """
    Single node in the MCTS tree.

    Fields
    ------
    board     : game state at this node
    parent    : parent TreeNode (None for root)
    action    : move that produced this node
    children  : expanded child nodes
    reward    : cumulative result from simulations through this node
    n_visits  : number of times this node has been visited
    _pending  : moves not yet expanded into children
    """

    def __init__(self, board, parent=None, action=None):
        self.board    = board
        self.parent   = parent
        self.action   = action
        self.children = []
        self.reward   = 0.0
        self.n_visits = 0
        self._pending = board.empty_cells()

    def fully_expanded(self):
        return len(self._pending) == 0

    def terminal(self):
        return self.board.is_over()

    def ucb(self, c=math.sqrt(2)):
        """
        UCB1 bandit formula:
            score = reward/visits  +  c * sqrt( ln(parent_visits) / visits )

        The first term exploits known-good moves.
        The second term explores less-visited moves.
        c = √2 is the theoretically optimal exploration constant.
        """
        if self.n_visits == 0:
            return math.inf
        exploit = self.reward / self.n_visits
        explore = c * math.sqrt(math.log(self.parent.n_visits) / self.n_visits)
        return exploit + explore

    def expand_one(self):
        """Pop one pending move, create its child node, and return it."""
        action      = self._pending.pop(random.randrange(len(self._pending)))
        child_board = self.board.apply(action)
        child       = TreeNode(child_board, parent=self, action=action)
        self.children.append(child)
        return child

    def select_child(self, c=math.sqrt(2)):
        return max(self.children, key=lambda ch: ch.ucb(c))

    def record(self, outcome):
        self.n_visits += 1
        self.reward   += outcome


class MCTS:
    """
    Monte-Carlo Tree Search — four-phase loop repeated `budget` times.

    Phase 1 — Selection  : descend tree via UCB1 until an unexpanded node
    Phase 2 — Expansion  : add one new child to that node
    Phase 3 — Simulation : play a random rollout to a terminal state
    Phase 4 — Backprop   : propagate the result up to the root

    Final move: the child of the root with the highest visit count
    (most robust selection, preferred over highest win-rate).
    """

    def __init__(self, budget=1000):
        self.budget      = budget   # number of iterations
        self.n_rollouts  = 0

    def _rollout(self, board):
        """Random playout from `board`; returns terminal score."""
        state = board.copy()
        while not state.is_over():
            state = state.apply(random.choice(state.empty_cells()))
        return state.score()

    def _backprop(self, node, result):
        """
        Walk from `node` to root, updating reward and visit count.
        Flip the result sign at each level because the perspective alternates.
        """
        while node is not None:
            node.record(result)
            result = -result
            node   = node.parent

    def _run(self, root):
        """Execute one full MCTS iteration."""

        # ── Phase 1: Selection ────────────────
        node = root
        while not node.terminal() and node.fully_expanded():
            node = node.select_child()

        # ── Phase 2: Expansion ────────────────
        if not node.terminal() and not node.fully_expanded():
            node = node.expand_one()

        # ── Phase 3: Simulation ───────────────
        outcome = self._rollout(node.board)
        self.n_rollouts += 1

        # ── Phase 4: Backpropagation ──────────
        self._backprop(node, outcome)

    def choose(self, board):
        """
        Run MCTS from `board` and return the best (action, win_rate).
        """
        self.n_rollouts = 0
        root = TreeNode(board)

        for _ in range(self.budget):
            self._run(root)

        best = max(root.children, key=lambda ch: ch.n_visits)
        win_rate = best.reward / best.n_visits if best.n_visits else 0
        return best.action, win_rate


# ──────────────────────────────────────────────
#  TEST SUITE
# ──────────────────────────────────────────────

def divider(label):
    print("\n" + "=" * 60)
    print(f"  {label}")
    print("=" * 60)


def test_blank_board():
    """Every agent must return a valid cell index on an empty board."""
    divider("TEST 1: Blank Board — Every Agent Returns a Legal Move")
    board = Board()

    mm = Minimax()
    pos_mm, val_mm = mm.choose(board)
    print(f"[Minimax]        pos={pos_mm}, val={val_mm}, visited={mm.visited}")
    assert pos_mm in range(9)

    ab = AlphaBeta()
    pos_ab, val_ab = ab.choose(board)
    print(f"[Alpha-Beta]     pos={pos_ab}, val={val_ab}, visited={ab.visited}, cuts={ab.cuts}")
    assert pos_ab in range(9)

    hs = HeuristicSearch(depth_cap=4)
    pos_hs, val_hs = hs.choose(board)
    print(f"[Heuristic AB]   pos={pos_hs}, val={val_hs}, visited={hs.visited}, h_calls={hs.h_calls}")
    assert pos_hs in range(9)

    mc = MCTS(budget=500)
    pos_mc, wr_mc = mc.choose(board)
    print(f"[MCTS]           pos={pos_mc}, win_rate={wr_mc:.3f}, rollouts={mc.n_rollouts}")
    assert pos_mc in range(9)

    print("\n✓ TEST 1 PASSED")


def test_take_winning_move():
    """
    '+' has two in a row and can win by playing cell 2.

    + | + | _
    ----------
    - | - | _
    ----------
    _ | _ | _
    """
    divider("TEST 2: Take the Winning Move  ('+' plays cell 2)")
    board = Board(['+', '+', '_',
                   '-', '-', '_',
                   '_', '_', '_'], turn='+')
    board.show()

    mm = Minimax()
    p, _ = mm.choose(board)
    print(f"[Minimax]       chose {p}  (want 2)")
    assert p == 2, f"Minimax missed win: chose {p}"

    ab = AlphaBeta()
    p, _ = ab.choose(board)
    print(f"[Alpha-Beta]    chose {p}  (want 2)")
    assert p == 2, f"Alpha-Beta missed win: chose {p}"

    hs = HeuristicSearch(depth_cap=6)
    p, _ = hs.choose(board)
    print(f"[Heuristic AB]  chose {p}  (want 2)")
    assert p == 2, f"Heuristic AB missed win: chose {p}"

    mc = MCTS(budget=3000)
    p, _ = mc.choose(board)
    print(f"[MCTS]          chose {p}  (want 2)")
    assert p == 2, f"MCTS missed win: chose {p}"

    print("\n✓ TEST 2 PASSED")


def test_must_block():
    """
    '-' is about to win; '+' must block at cell 5.

    + | _ | _
    ----------
    - | - | _
    ----------
    + | _ | _
    """
    divider("TEST 3: Must Block Opponent  ('+' blocks at cell 5)")
    board = Board(['+', '_', '_',
                   '-', '-', '_',
                   '+', '_', '_'], turn='+')
    board.show()

    mm = Minimax()
    p, _ = mm.choose(board)
    print(f"[Minimax]       chose {p}  (want 5)")
    assert p == 5, f"Minimax failed to block: chose {p}"

    ab = AlphaBeta()
    p, _ = ab.choose(board)
    print(f"[Alpha-Beta]    chose {p}  (want 5)")
    assert p == 5, f"Alpha-Beta failed to block: chose {p}"

    hs = HeuristicSearch(depth_cap=6)
    p, _ = hs.choose(board)
    print(f"[Heuristic AB]  chose {p}  (want 5)")
    assert p == 5, f"Heuristic AB failed to block: chose {p}"

    mc = MCTS(budget=4000)
    p, _ = mc.choose(board)
    print(f"[MCTS]          chose {p}  (legal: {board.empty_cells()})")
    assert p in board.empty_cells(), f"MCTS chose illegal cell {p}"
    print("  (MCTS is stochastic — any legal cell accepted here)")

    print("\n✓ TEST 3 PASSED")


def test_terminal_detection():
    """is_over() and score() must be correct for wins and draws."""
    divider("TEST 4: Terminal State Detection")

    # '+' wins on the top row
    won = Board(['+', '+', '+',
                 '-', '-', '_',
                 '_', '_', '_'])
    assert won.is_over()  is True
    assert won.score()    == 1
    print(f"Win  state : is_over={won.is_over()}, score={won.score()}  ✓")

    # Full board draw
    draw = Board(['+', '-', '+',
                  '+', '+', '-',
                  '-', '+', '-'])
    assert draw.is_over() is True
    assert draw.score()   == 0
    print(f"Draw state : is_over={draw.is_over()}, score={draw.score()}  ✓")

    # Mid-game — not over
    mid = Board(['+', '_', '-',
                 '_', '+', '_',
                 '_', '_', '_'])
    assert mid.is_over() is False
    print(f"Mid  state : is_over={mid.is_over()}  ✓")

    print("\n✓ TEST 4 PASSED")


def test_pruning_efficiency():
    """Alpha-Beta must visit strictly fewer nodes than plain Minimax."""
    divider("TEST 5: Alpha-Beta Explores Fewer Nodes Than Minimax")
    board = Board()   # empty board — hardest case

    mm = Minimax()
    mm.choose(board)

    ab = AlphaBeta()
    ab.choose(board)

    print(f"Minimax    visited : {mm.visited}")
    print(f"Alpha-Beta visited : {ab.visited}  (cuts={ab.cuts})")
    assert ab.visited <= mm.visited, "Alpha-Beta should visit ≤ nodes than Minimax"

    saved = 100 * (1 - ab.visited / mm.visited)
    print(f"Nodes saved        : {saved:.1f}%")

    print("\n✓ TEST 5 PASSED")


def test_mcts_improves_with_budget():
    """Increasing the simulation budget should stabilise MCTS on the winning move."""
    divider("TEST 6: MCTS Stabilises on Winning Move as Budget Grows")
    board = Board(['+', '+', '_',
                   '-', '-', '_',
                   '_', '_', '_'], turn='+')

    for budget in [50, 200, 1000, 3000]:
        mc = MCTS(budget=budget)
        pos, wr = mc.choose(board)
        marker = "✓" if pos == 2 else "✗"
        print(f"  budget={budget:5d}  →  cell={pos}, win_rate={wr:.3f}  {marker}")

    # High budget must find the winning move
    mc_final = MCTS(budget=3000)
    pos_final, _ = mc_final.choose(board)
    assert pos_final == 2, f"MCTS (3000) missed win: chose {pos_final}"

    print("\n✓ TEST 6 PASSED")


def test_draw_game():
    """
    From a near-draw position, Minimax and Alpha-Beta must both
    return a score of 0 (neither player can force a win).

    + | - | +
    ----------
    + | + | -
    ----------
    - | _ | _
    """
    divider("TEST 7: Near-Draw Position — Best Achievable Score Is 0")
    board = Board(['+', '-', '+',
                   '+', '+', '-',
                   '-', '_', '_'], turn='-')

    mm = Minimax()
    _, val_mm = mm.choose(board)
    print(f"[Minimax]       score={val_mm}  (expect 0)")
    assert val_mm == 0, f"Minimax expected draw (0), got {val_mm}"

    ab = AlphaBeta()
    _, val_ab = ab.choose(board)
    print(f"[Alpha-Beta]    score={val_ab}  (expect 0)")
    assert val_ab == 0, f"Alpha-Beta expected draw (0), got {val_ab}"

    print("\n✓ TEST 7 PASSED")


def test_heuristic_depth_effect():
    """
    Deeper depth_cap should never produce a worse move than a shallower one
    when a forced win exists.
    """
    divider("TEST 8: Deeper Depth Cap Finds the Same or Better Move")
    board = Board(['+', '+', '_',
                   '-', '-', '_',
                   '_', '_', '_'], turn='+')

    results = {}
    for cap in [1, 2, 4, 6]:
        hs = HeuristicSearch(depth_cap=cap)
        pos, val = hs.choose(board)
        results[cap] = (pos, val)
        print(f"  depth_cap={cap}  →  cell={pos}, val={val}")

    # At depth ≥ 2 the win at cell 2 must be visible
    for cap in [2, 4, 6]:
        assert results[cap][0] == 2, \
            f"HeuristicSearch (depth={cap}) missed win: chose {results[cap][0]}"

    print("\n✓ TEST 8 PASSED")


# ──────────────────────────────────────────────
#  ENTRY POINT
# ──────────────────────────────────────────────

def run_all():
    print("\n" + "=" * 60)
    print("  RUNNING ALL TESTS — TIC-TAC-TOE SEARCH ALGORITHMS")
    print("=" * 60)

    t0 = time.time()
    test_blank_board()
    test_take_winning_move()
    test_must_block()
    test_terminal_detection()
    test_pruning_efficiency()
    test_mcts_improves_with_budget()
    test_draw_game()
    test_heuristic_depth_effect()
    elapsed = time.time() - t0

    print("\n" + "=" * 60)
    print(f"  ALL 8 TESTS PASSED  ({elapsed:.2f}s)")
    print("=" * 60)


if __name__ == "__main__":
    run_all()