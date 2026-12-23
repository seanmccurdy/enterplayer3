// Fast C++17 64-bit bitboard Othello alpha-beta evaluator for Playlab V4 adapter (<5 ms at depth 5-6).
#include <cstdint>
#include <algorithm>
#include <cmath>

namespace {

constexpr uint64_t NOT_A = 0xfefefefefefefefeULL;
constexpr uint64_t NOT_H = 0x7f7f7f7f7f7f7f7fULL;
constexpr uint64_t CORNERS = (1ULL << 0) | (1ULL << 7) | (1ULL << 56) | (1ULL << 63);
constexpr uint64_t EDGES = 0xff818181818181ffULL & ~CORNERS;

inline uint64_t shift_n(uint64_t b) { return b >> 8; }
inline uint64_t shift_s(uint64_t b) { return b << 8; }
inline uint64_t shift_e(uint64_t b) { return (b & NOT_H) << 1; }
inline uint64_t shift_w(uint64_t b) { return (b & NOT_A) >> 1; }
inline uint64_t shift_ne(uint64_t b) { return (b & NOT_H) >> 7; }
inline uint64_t shift_nw(uint64_t b) { return (b & NOT_A) >> 9; }
inline uint64_t shift_se(uint64_t b) { return (b & NOT_H) << 9; }
inline uint64_t shift_sw(uint64_t b) { return (b & NOT_A) << 7; }

template <typename Fn>
inline uint64_t dir_moves(uint64_t me, uint64_t op, uint64_t empty, Fn sh) {
    uint64_t m = sh(me) & op;
    for (int i = 0; i < 5; ++i) m |= sh(m) & op;
    return sh(m) & empty;
}

inline uint64_t gen_moves(uint64_t me, uint64_t op) {
    uint64_t empty = ~(me | op);
    return dir_moves(me, op, empty, shift_n)
         | dir_moves(me, op, empty, shift_s)
         | dir_moves(me, op, empty, shift_e)
         | dir_moves(me, op, empty, shift_w)
         | dir_moves(me, op, empty, shift_ne)
         | dir_moves(me, op, empty, shift_nw)
         | dir_moves(me, op, empty, shift_se)
         | dir_moves(me, op, empty, shift_sw);
}

template <typename Fn>
inline uint64_t dir_flips(uint64_t sq, uint64_t me, uint64_t op, Fn sh) {
    uint64_t f = sh(sq) & op;
    for (int i = 0; i < 5; ++i) f |= sh(f) & op;
    return (sh(f) & me) ? f : 0ULL;
}

inline uint64_t calc_flips(int sq_idx, uint64_t me, uint64_t op) {
    uint64_t sq = 1ULL << sq_idx;
    return dir_flips(sq, me, op, shift_n)
         | dir_flips(sq, me, op, shift_s)
         | dir_flips(sq, me, op, shift_e)
         | dir_flips(sq, me, op, shift_w)
         | dir_flips(sq, me, op, shift_ne)
         | dir_flips(sq, me, op, shift_nw)
         | dir_flips(sq, me, op, shift_se)
         | dir_flips(sq, me, op, shift_sw);
}

inline int popc(uint64_t x) { return __builtin_popcountll(x); }

double eval_bb(uint64_t me, uint64_t op) {
    int empties = 64 - popc(me | op);
    int my_d = popc(me), op_d = popc(op);
    if (empties == 0) {
        return my_d > op_d ? 60.0 + (my_d - op_d) : (my_d < op_d ? -60.0 + (my_d - op_d) : 0.0);
    }
    int my_c = popc(me & CORNERS), op_c = popc(op & CORNERS);
    int my_m = popc(gen_moves(me, op)), op_m = popc(gen_moves(op, me));
    int my_e = popc(me & EDGES), op_e = popc(op & EDGES);

    // X-square penalty when adjacent corner is empty
    double x_pen = 0.0;
    const int xs[4][2] = {{9, 0}, {14, 7}, {49, 56}, {54, 63}};
    for (int i = 0; i < 4; ++i) {
        uint64_t cm = 1ULL << xs[i][1];
        if (!((me | op) & cm)) {
            uint64_t xm = 1ULL << xs[i][0];
            if (me & xm) x_pen -= 1.6;
            else if (op & xm) x_pen += 1.6;
        }
    }

    double phase = 1.0 - empties / 60.0;
    return 3.2 * (my_c - op_c)
         + (1.5 - 0.7 * phase) * ((my_m - op_m) / 4.0)
         + 0.25 * (my_e - op_e)
         + x_pen
         + (-0.5 + 2.6 * phase) * ((my_d - op_d) / 12.0);
}

double negamax(uint64_t me, uint64_t op, int depth, double alpha, double beta, bool prev_pass) {
    uint64_t mv = gen_moves(me, op);
    if (depth == 0) return eval_bb(me, op);
    if (!mv) {
        if (prev_pass) {
            int diff = popc(me) - popc(op);
            return diff > 0 ? 60.0 + diff : (diff < 0 ? -60.0 + diff : 0.0);
        }
        return -negamax(op, me, depth - 1, -beta, -alpha, true);
    }
    // Simple move ordering: corners first!
    uint64_t order[2] = {mv & CORNERS, mv & ~CORNERS};
    double best = -1e9;
    for (int g = 0; g < 2; ++g) {
        uint64_t bits = order[g];
        while (bits) {
            int sq = __builtin_ctzll(bits);
            bits &= bits - 1;
            uint64_t fl = calc_flips(sq, me, op);
            double v = -negamax(op ^ fl, me | (1ULL << sq) | fl, depth - 1, -beta, -alpha, false);
            if (v > best) best = v;
            if (v > alpha) alpha = v;
            if (alpha >= beta) return best;
        }
    }
    return best;
}

}  // namespace

extern "C" {
double othello_search_child(uint64_t me, uint64_t op, int sq, int depth) {
    uint64_t fl = calc_flips(sq, me, op);
    uint64_t nme = me | (1ULL << sq) | fl;
    uint64_t nop = op ^ fl;
    return -negamax(nop, nme, depth, -1e9, 1e9, false);
}
}
