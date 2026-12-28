/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * generate.c - token generation with optional speculative decoding (see
 * generate.h).
 */
#include "generate.h"

#include "common/pool.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MAX_SPEC_K JANAS_GEN_MAX_K
#define SPEC_Q_CAP 256 /* support of a sampled MTP proposal kept for verification */
/* The MTP draft head is sharper than the target's top-k/top-p sampling
   distribution: the proposal q is tempered, the target p and its acceptance
   check unchanged (screened 0.7/1.0/1.4/1.8, 1.4 best). */
#define MTP_DRAFT_TEMP_SCALE 1.4f
/* passes without drafting before spec_auto retries: doubles after every
   retry that still does not pay, back to the minimum when one does */
#define AUTO_RETRY_MIN 32
#define AUTO_RETRY_MAX 128
/*
 * Turning the drafts off is a heavy thing to do on a light measurement, and
 * the measurement is not even of like with like: the cost of a plain pass is
 * learned only on the passes that make no draft, which are the first of a
 * reply, where the context is shortest and the cache warmest, while the cost
 * of a speculative pass is learned all the way through. Read as it was, that
 * comparison leans towards switching off. So: the drafts must lose by more
 * than a margin, they must lose three judgements running, and the plain cost
 * they are judged against must have been measured in the last few dozen
 * passes - without that, there is nothing honest to compare them with and
 * they stay on. Measured on 21 Sep 2026, before this: one unlucky judgement
 * put the drafts off for 512 passes, longer than the reply, and 1301 tokens
 * came out at 19 token/s where they would have come out at 26.
 */
#define AUTO_MARGIN 0.95 /* the drafts must lose by more than this */
#define AUTO_STRIKES 3   /* judgements running before they go off */
#define AUTO_PROBE                                                             \
    64                 /* passes between two plain ones, to keep the           \
                          baseline a measurement of the work at hand */
#define AUTO_FRESH 128 /* passes: how old the plain cost may be */
#define AUTO_WARM 16   /* speculative passes to learn before judging */

static double now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

/*
 * Lookup draft: the longest suffix of the history (3, 2, then 1 token) that
 * occurred before, most recent occurrence first; the tokens that followed it
 * are the draft. Returns the draft length (0 when nothing matches).
 */
static int lookup_draft(const int32_t *hist, uint32_t n, int k, int32_t *draft)
{
    for (uint32_t len = 3; len >= 1; len--) {
        if (n <= len)
            continue;
        const int32_t *suffix = hist + n - len;
        for (uint32_t start = n - len; start-- > 0;) {
            if (memcmp(hist + start, suffix, len * sizeof(int32_t)) != 0)
                continue;
            uint32_t from = start + len;
            int got = 0;
            while (got < k && from + (uint32_t)got < n) {
                draft[got] = hist[from + (uint32_t)got];
                got++;
            }
            if (got > 0)
                return got;
        }
    }
    return 0;
}

/*
 * Planner of MTP drafts (spec_auto): how many of the available drafts to
 * verify, from costs and odds measured while generating. t[n] is the time
 * of a pass over n tokens (moving average; missing sizes interpolated
 * linearly); the chance that a draft survives is its product of MTP
 * probabilities, calibrated on the outcomes of earlier verifications in
 * bins. A chained draft also costs one step of the MTP block (chain,
 * moving average). The plan maximizes expected tokens per second,
 * (1 + sum of survival chances) / (t(1 + drafts) + chain steps).
 */
#define CAL_BINS 10

struct planner {
    double t[MAX_SPEC_K + 2], chain;
    double tried[CAL_BINS], won[CAL_BINS];
    /* lookup drafts have no probability of their own to calibrate: what is
       measured instead is how often the draft in each position survived,
       which is the same thing the planner needs */
    double lk_tried[MAX_SPEC_K], lk_won[MAX_SPEC_K];
    double dcost; /* what one pass of the drafting model costs */
};

/* Halved when the first position has seen this many drafts, so that the
   estimate follows the text instead of averaging a whole conversation. */
#define LK_WINDOW 192

static int cal_bin(float surv)
{
    int b = (int)(surv * CAL_BINS);
    return b < 0 ? 0 : (b >= CAL_BINS ? CAL_BINS - 1 : b);
}

/*
 * Calibrated survival chance: the bin's record, the raw value as a prior
 * worth two trials. The MTP block's own probabilities are pessimistic -
 * measured on Italian prose with the drafts forced, a guess of 0.2-0.3
 * survived 35% of the time and one of 0.3-0.4, 44%, against a break-even of
 * 29% - but adding an optimism that fades as a bin fills (0.3 / sqrt(n),
 * tried on 20 Sep 2026) made the planner slower, not faster: it spends the
 * drafts it gains on the bins below 0.2, which really are that bad.
 */
static double cal_chance(const struct planner *p, float surv)
{
    int b = cal_bin(surv);
    return (p->won[b] + 2.0 * surv) / (p->tried[b] + 2.0);
}

static double pass_cost(const struct planner *p, int n)
{
    if (p->t[n] > 0)
        return p->t[n];
    int lo = 0, hi = 0; /* nearest measured sizes around n */
    for (int i = n - 1; i >= 1 && !lo; i--)
        if (p->t[i] > 0)
            lo = i;
    for (int i = n + 1; i <= MAX_SPEC_K + 1 && !hi; i++)
        if (p->t[i] > 0)
            hi = i;
    if (lo && hi)
        return p->t[lo] + (p->t[hi] - p->t[lo]) * (n - lo) / (hi - lo);
    int a = lo ? lo : hi;
    if (!a)
        return n; /* nothing measured yet: proportional */
    /* one side only: assume each token adds 30% of a plain pass */
    double one = p->t[1] > 0 ? p->t[1] : p->t[a] / (1.0 + 0.3 * (a - 1));
    return p->t[a] + 0.3 * one * (n - a);
}

/*
 * How often the draft in position i survived, with a prior of one half worth
 * two trials so that a session starts by trying. The value is the chance of
 * reaching that position and being right, not a conditional one: that is
 * what the planner adds up.
 */
static double lk_chance(const struct planner *p, int i)
{
    return (p->lk_won[i] + 1.0) / (p->lk_tried[i] + 2.0);
}

/*
 * How many of the drafts the context offered are worth verifying. Same
 * economics as the planner below, and the same reason to exist: a fixed
 * number can only be right for one kind of text on one kind of model. On a
 * dense model a second token in the pass costs 6% and on a mixture 28% -
 * two tokens route to different experts - while the drafts copied from the
 * context survive 11% of the time on free prose and 65% on a table. Four,
 * which is what this engine asked for until 22 Sep 2026, was slower than no
 * drafts at all on prose: 0.89x on Qwen3-4B, 0.82x on Qwen3-30B.
 */
static int plan_lookup(const struct planner *p, int avail, double per_draft)
{
    double expect = 1.0, best_rate = 1.0 / pass_cost(p, 1);
    int best = 0;
    for (int i = 0; i < avail; i++) {
        expect += lk_chance(p, i);
        double rate = expect / (pass_cost(p, i + 2) + per_draft * (i + 1));
        if (rate > best_rate) {
            best_rate = rate;
            best = i + 1;
        }
    }
    return best;
}

/* At most k drafts, and no more than the pass the model holds worth
   asking for takes (janas_llm_model_pass_cap: the GPU's shaders of a few
   vectors): the planner's line through the costs it has measured cannot
   see the step past them, and paid for one pass to learn it. */
static int drafts_cap(const struct janas_llm_model *m, int k)
{
    uint32_t cap = janas_llm_model_pass_cap(m);
    return cap > 1 && k > (int)cap - 1 ? (int)cap - 1 : k;
}

static int plan_drafts(const struct planner *p, const float *survs, int avail)
{
    double expect = 1.0, best_rate = 1.0 / pass_cost(p, 1);
    int best = 0;
    for (int i = 0; i < avail; i++) {
        expect += cal_chance(p, survs[i]);
        double rate = expect / (pass_cost(p, i + 2) + p->chain * i);
        if (rate > best_rate) {
            best_rate = rate;
            best = i + 1;
        }
    }
    return best;
}

struct mtp_sample {
    uint64_t rng; /* draft proposal's own sequence, not the target sampler's */
    struct janas_sample_params p;
    uint32_t cap;
    int32_t *q_ids;
    float *q_probs;
    uint32_t *q_n;
};

static int mtp_draft_sampled(struct janas_llm_model *m, const int32_t *tokens,
                             const float *hidden, uint32_t n, uint32_t pos0,
                             struct mtp_sample *ms, int idx, int32_t *token,
                             float *conf)
{
    const int32_t *ids = NULL;
    const float *lg = NULL;
    uint32_t nr = 0;
    if (janas_llm_mtp_draft_prep(m, tokens, hidden, n, pos0, &ids, &lg,
                                 &nr) != 0)
        return -1;
    uint32_t qn = 0;
    int32_t qt = 0;
    float qp = 0;
    if (janas_sampler_draft_dist(&ms->p, lg, ids, nr, &ms->rng,
                                 (int32_t)janas_llm_model_n_vocab(m), &qt, &qp,
                                 ms->q_ids + (size_t)idx * ms->cap,
                                 ms->q_probs + (size_t)idx * ms->cap, &qn,
                                 ms->cap) != 0)
        return -1;
    ms->q_n[idx] = qn;
    *token = qt;
    *conf = qp;
    return 0;
}

/*
 * After a pass at position pos that accepted acc drafts: the MTP rows of the
 * new tokens (token t_{i+1} with the main model's h_i, at position i, for
 * i = pos .. pos + acc), which keep the block's KV cache complete; then, if
 * drafting, its guess after the last one and k - 1 more, each chained on the
 * block's own hidden state. MTP positions past the accepted ones are
 * overwritten by the next call, as in the main KV cache.
 */
static int is_stop(const struct janas_gen_options *o, int32_t t);

/*
 * After a pass at position pos that accepted acc drafts: the MTP rows of the
 * new tokens (token t_{i+1} with the main model's h_i, at position i, for
 * i = pos .. pos + acc), which keep the block's KV cache complete; then, if
 * drafting, its guess after the last one and k - 1 more, each chained on the
 * block's own hidden state. MTP positions past the accepted ones are
 * overwritten by the next call, as in the main KV cache. Adaptive chains
 * (blockspec) stop on the cumulative confidence and on a stop token draft.
 */
static int mtp_step(struct janas_llm_model *m, const int32_t *hist,
                    uint32_t pos, uint32_t acc, int k, int drafting,
                    float min_conf, struct planner *pl, struct mtp_sample *ms,
                    const struct janas_gen_options *o, float *hrow,
                    int32_t *draft, float *survs, int *n_draft)
{
    /* a row of hidden state: d_model, or qwen4exp's streams */
    uint32_t dm = janas_llm_model_hidden_width(m);
    *n_draft = 0;
    janas_llm_mtp_note_tokens(m, hist + pos + 1, acc + 1);
    if (!drafting)
        return janas_llm_mtp_forward(m, hist + pos + 1,
                                     janas_llm_model_hidden(m), acc + 1, pos,
                                     NULL, 0);
    float conf;
    if (ms ? mtp_draft_sampled(m, hist + pos + 1, janas_llm_model_hidden(m),
                               acc + 1, pos, ms, 0, &draft[0], &conf) != 0
           : janas_llm_mtp_draft(m, hist + pos + 1,
                                 janas_llm_model_hidden(m), acc + 1, pos,
                                 &draft[0], &conf) != 0)
        return -1;
    /* a chained draft counts only if every one before it is accepted too:
       the chain goes on while the product of the probabilities, the
       chance that the draft survives, stays above min_conf */
    float surv = conf;
    if (surv < min_conf)
        return 0; /* not sure enough: a plain pass is cheaper */
    survs[0] = surv;
    memcpy(hrow, janas_llm_mtp_hidden(m) + (size_t)acc * dm,
           dm * sizeof(float));
    int got = 1;
    int draft_stop = o && is_stop(o, draft[0]);
    for (; got < k && !draft_stop; got++) {
        /* planning: chain on only while the last draft is worth verifying
           (the chances only fall along the chain) */
        if (pl && plan_drafts(pl, survs, got) < got)
            break;
        double tc = now();
        uint32_t at = janas_llm_mtp_chain_fixed(m) ? pos + acc
                                                   : pos + acc + (uint32_t)got;
        if ((ms ? mtp_draft_sampled(m, &draft[got - 1], hrow, 1, at, ms, got,
                                    &draft[got], &conf)
                : janas_llm_mtp_draft(m, &draft[got - 1], hrow, 1, at,
                                      &draft[got], &conf)) != 0 ||
            (surv *= conf) < min_conf)
            break; /* past the context, or not sure enough */
        survs[got] = surv;
        memcpy(hrow, janas_llm_mtp_hidden(m), dm * sizeof(float));
        if (o && is_stop(o, draft[got])) {
            got++; /* the stop token draft is verified, nothing chains on */
            break;
        }
        if (pl) {
            double d = now() - tc;
            pl->chain = pl->chain > 0 ? 0.8 * pl->chain + 0.2 * d : d;
        }
    }
    *n_draft = got;
    return 0;
}

/* What was learned of the tokens generated lately, by position (a ring:
   a pass generates at most MAX_SPEC_K + 1, and they are read soon after) */
#define LP_RING 64
#define CK_MAX                                                                 \
    8 /* checkpoints kept: a reply and the tools' turns before it              \
       */

struct janas_llm_session {
    struct janas_llm_model *m;
    /* the tokens this session's replies may have (janas_llm_session_vocab),
       n_vocab_set of them; 0: the whole vocabulary */
    int32_t *vocab_set;
    uint32_t n_vocab_set;
    struct janas_gen_options o;
    uint32_t nv, cap; /* vocabulary, context */
    /* hist[0 .. n): the sequence; hist[0 .. n_kv) are in the model's state
       (the pending last token is not, until a pass takes it); hist[0 ..
       ret) were appended or returned; a pass rewinds no further than
       call_start, the first position of the model's last forward call */
    int32_t *hist;
    uint32_t n, n_kv, ret, call_start;
    /* hist's length when the sampler's sequence last started again (its
       seed set): the tokens before it were drawn from the sequence that
       ended there, and taking them back must not move the new one (a
       reply after a cut one with drafts drew from seed - 3 steps; review
       of 15 Dec 2026) */
    uint32_t seeded_at;
    float *logits, *hrow;
    struct janas_sampler *smp;
    struct janas_token_lp *lp; /* LP_RING of them, when logprobs are on */
    uint32_t lp_pos[LP_RING];  /* the position each one belongs to, + 1 */
    int mtp;
    /* speculation */
    double single_cost, spec_cost, gain;
    uint32_t single_at; /* pass at which single_cost was last measured */
    uint32_t spec_seen; /* speculative passes since drafting resumed */
    int could_draft;    /* whether the pass before this one could draft */
    int strikes;        /* judgements running against the drafts */
    uint32_t off_left, retry;
    int32_t mdraft[MAX_SPEC_K];
    float msurv[MAX_SPEC_K];
    int n_mdraft; /* MTP drafts ready for the next pass */
    float draft_min_conf; /* adaptive chain cutoff, 0: planner alone */
    int draft_conf_set;
    int draft_chain_k;
    /* sampled MTP: the chain cutoff follows how many drafts lately survive;
       greedy keeps the fixed 0.7 / 4 so its output does not move */
    float draft_acc_ewma;
    int draft_acc_seen;
    int draft_conf_fixed, draft_chain_fixed, draft_adapt;
    int rt_ready; /* the last CPU decode pass read no experts from disk:
                     the next one may run at the realtime class (R58/R59) */
    int sampled_mtp; /* JANAS_MTP_SAMPLED: sampled proposal and verification */
    int pl_persist;  /* planner's shared calibration file stays untouched */
    uint64_t drng;   /* draft proposals' own random sequence */
    int32_t mq_ids[MAX_SPEC_K][SPEC_Q_CAP];
    float mq_probs[MAX_SPEC_K][SPEC_Q_CAP];
    uint32_t mq_n[MAX_SPEC_K];
    int pl_sig_on;
    float pl_sig_t, pl_sig_p, pl_sig_min;
    int32_t pl_sig_k;
    /* the drafting model: the last position whose KV it holds for certain,
       and room for its logits */
    uint32_t dpos;
    int dpos_set;
    float *dlogits;
    struct planner pl;
    struct janas_gen_stats st;
    /* its sequence (NULL: the model's own); held: a step of several read a
       block of its prompt, which prefill_step then does not read again */
    struct janas_seq *seq;
    int held;
    /* checkpoints (janas_llm_session_want_checkpoint), the last CK_MAX
       taken, in the order of their positions: ck[i] of positions 0 ..
       ck_n[i] - 1 as hist has them */
    struct janas_llm_state *ck[CK_MAX];
    uint32_t ck_n[CK_MAX];
    int n_ck;
    uint32_t ck_want; /* where the prompt's reading stops to take one, or 0 */
};

static void on_seq(const struct janas_llm_session *s);

static int sampled_mtp_on(const struct janas_llm_session *s)
{
    const char *e = getenv("JANAS_MTP_SAMPLED");
    if (!e || !*e || atoi(e) == 0)
        return 0;
    if (!s->mtp || s->o.spec_mode != JANAS_SPEC_MTP || s->o.draft)
        return 0;
    if (!janas_llm_mtp_sampled_ok(s->m))
        return 0;
    return janas_sampler_spec_ok(s->smp);
}

static void mtp_sampled_refresh(struct janas_llm_session *s)
{
    int was = s->sampled_mtp;
    int now = sampled_mtp_on(s);
    int reset_pl =
        now && (!was || !s->pl_sig_on || s->pl_sig_t != s->o.temperature ||
                s->pl_sig_k != s->o.top_k || s->pl_sig_p != s->o.top_p ||
                s->pl_sig_min != s->o.min_p);
    s->sampled_mtp = now;
    if (now) {
        if (reset_pl) {
            memset(s->pl.tried, 0, sizeof s->pl.tried);
            memset(s->pl.won, 0, sizeof s->pl.won);
            s->pl.chain = 0;
        }
        s->pl_sig_on = 1;
        s->pl_sig_t = s->o.temperature;
        s->pl_sig_k = s->o.top_k;
        s->pl_sig_p = s->o.top_p;
        s->pl_sig_min = s->o.min_p;
        s->pl_persist = 0;
    } else if (was) {
        s->pl_sig_on = 0;
        s->pl_persist = 0;
    } else {
        s->pl_sig_on = 0;
    }
    if (was != now)
        memset(s->mq_n, 0, sizeof s->mq_n);
}

static uint64_t draft_seed(uint64_t seed)
{
    uint64_t z = seed ^ 0x9e3779b97f4a7c15ull;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    z ^= z >> 31;
    return z ? z : 0x9e3779b97f4a7c15ull;
}

/* the checkpoints from position `from` on dropped (0: all) */
static void ck_drop_from(struct janas_llm_session *s, uint32_t from)
{
    while (s->n_ck > 0 && s->ck_n[s->n_ck - 1] > from) {
        s->n_ck--;
        janas_llm_state_free(s->ck[s->n_ck]);
        s->ck[s->n_ck] = NULL;
    }
}

static void ck_drop(struct janas_llm_session *s)
{
    ck_drop_from(s, 0);
}

/* a call of n tokens from pos, ended where a checkpoint is wanted */
static uint32_t ck_cut(const struct janas_llm_session *s, uint32_t pos,
                       uint32_t n)
{
    return s->ck_want > pos && s->ck_want < pos + n ? s->ck_want - pos : n;
}

/* the checkpoint taken, standing where it is wanted */
static void ck_take(struct janas_llm_session *s)
{
    if (!s->ck_want || s->n_kv != s->ck_want)
        return;
    s->ck_want = 0;
    on_seq(s);
    struct janas_llm_state *st = janas_llm_model_checkpoint(s->m, s->n_kv);
    if (!st)
        return;                   /* without it, as before */
    ck_drop_from(s, s->n_kv - 1); /* one there already, or past it */
    if (s->n_ck == CK_MAX) {      /* the oldest goes */
        janas_llm_state_free(s->ck[0]);
        memmove(s->ck, s->ck + 1, (CK_MAX - 1) * sizeof(s->ck[0]));
        memmove(s->ck_n, s->ck_n + 1, (CK_MAX - 1) * sizeof(s->ck_n[0]));
        s->n_ck--;
    }
    s->ck[s->n_ck] = st;
    s->ck_n[s->n_ck++] = s->n_kv;
}

int janas_llm_session_want_checkpoint(struct janas_llm_session *s, uint32_t pos)
{
    /* only where going back needs one: a recurrent state, or a ring */
    if (!janas_llm_model_recurrent(s->m) && !janas_llm_model_has_rings(s->m))
        return 0;
    if (pos == 0 || pos <= s->n_kv || pos >= s->n)
        return -1;
    s->ck_want = pos;
    return 0;
}

/* the session's sequence made the model's current one, before any call,
   and its vocabulary the model's: one chat's restriction held the model's
   other chats to its words too (review of 15 Dec 2026) */
static void on_seq(const struct janas_llm_session *s)
{
    janas_llm_model_set_seq(s->m, s->seq);
    if (janas_llm_model_vocab_owner(s->m) != s) {
        if (s->n_vocab_set || janas_llm_model_vocab_owner(s->m))
            janas_llm_model_set_vocab(s->m, s->vocab_set, s->n_vocab_set);
        janas_llm_model_set_vocab_owner(s->m, s);
    }
}

int janas_llm_session_vocab(struct janas_llm_session *s, const int32_t *ids,
                            uint32_t n)
{
    int32_t *v = NULL;
    if (n) {
        v = malloc((size_t)n * sizeof(int32_t));
        if (!v)
            return -1;
        memcpy(v, ids, (size_t)n * sizeof(int32_t));
    }
    if (janas_llm_model_set_vocab(s->m, v, n) != 0) {
        free(v);
        /* the model's rows of before are no one's now */
        janas_llm_model_set_vocab_owner(s->m, NULL);
        janas_llm_model_set_vocab(s->m, NULL, 0);
        return -1;
    }
    janas_llm_model_set_vocab_owner(s->m, s);
    free(s->vocab_set);
    s->vocab_set = v;
    s->n_vocab_set = n;
    return 0;
}

static int valid_options(const struct janas_llm_model *m,
                         const struct janas_gen_options *o)
{
    return o->spec_k >= 1 && o->spec_k <= MAX_SPEC_K && o->n_stop >= 0 &&
           o->n_stop <= JANAS_GEN_MAX_STOP && o->temperature >= 0 &&
           o->top_k >= 0 && o->top_p >= 0 && o->min_p >= 0 &&
           o->more.n_stage >= 0 && o->more.n_stage <= JANAS_SAMPLE_MAX_STAGES &&
           o->more.mirostat >= 0 && o->more.mirostat <= 2 &&
           (o->spec_mode != JANAS_SPEC_MTP || janas_llm_model_has_mtp(m)) &&
           (o->spec_mode != JANAS_SPEC_DRAFT ||
            (o->draft &&
             janas_llm_model_n_vocab(o->draft) == janas_llm_model_n_vocab(m)));
}

/*
 * What the planner has learned about the drafts of this model on this
 * machine, kept between sessions: ten pairs of counts, a few hundred bytes.
 * Without it every chat starts by finding out again which guesses are worth
 * verifying, and pays for the finding out.
 */
static void planner_load(struct janas_llm_session *s)
{
    char path[1024];
    if (janas_llm_model_cache_file(s->m, "drafts", path, sizeof(path), 0) != 0)
        return;
    FILE *f = fopen(path, "rb");
    if (!f)
        return;
    double v[2 * CAL_BINS];
    if (fread(v, sizeof(v), 1, f) == 1)
        for (int b = 0; b < CAL_BINS; b++) {
            s->pl.tried[b] = v[b] >= 0 ? v[b] : 0;
            s->pl.won[b] = v[CAL_BINS + b] >= 0 ? v[CAL_BINS + b] : 0;
            if (s->pl.won[b] > s->pl.tried[b])
                s->pl.won[b] = s->pl.tried[b];
        }
    fclose(f);
}

static void planner_save(const struct janas_llm_session *s)
{
    char path[1024];
    if (janas_llm_model_cache_file(s->m, "drafts", path, sizeof(path), 1) != 0)
        return;
    double v[2 * CAL_BINS];
    double most = 0;
    for (int b = 0; b < CAL_BINS; b++)
        if (s->pl.tried[b] > most)
            most = s->pl.tried[b];
    /* old sessions must not outweigh what the machine does now */
    double shrink = most > 4096 ? 4096 / most : 1.0;
    for (int b = 0; b < CAL_BINS; b++) {
        v[b] = s->pl.tried[b] * shrink;
        v[CAL_BINS + b] = s->pl.won[b] * shrink;
    }
    FILE *f = fopen(path, "wb");
    if (!f)
        return;
    if (fwrite(v, sizeof(v), 1, f) != 1)
        remove(path);
    fclose(f);
}

int janas_llm_session_slide(struct janas_llm_session *s, uint32_t keep,
                            uint32_t drop)
{
    on_seq(s);
    if (!drop || keep + drop > s->n_kv || s->n_kv > s->n)
        return -1;
    ck_drop(s); /* the positions move */
    if (janas_llm_model_shift(s->m, keep, drop, s->n_kv) != 0)
        return -1;
    memmove(s->hist + keep, s->hist + keep + drop,
            (s->n - keep - drop) * sizeof(*s->hist));
    s->n -= drop;
    s->n_kv -= drop;
    s->ret = s->ret > keep + drop ? s->ret - drop : keep;
    s->call_start = s->n; /* positions moved: no rolling back across this */
    s->n_mdraft = 0;      /* the drafts were for the old positions */
    memset(s->mq_n, 0, sizeof s->mq_n);
    return 0;
}

/* The sampler's settings from the options; the random sequence restarts. */
static int sampler_setup(struct janas_llm_session *s)
{
    const struct janas_gen_options *o = &s->o;
    struct janas_sample_params sp = {
        .temperature = o->temperature,
        .top_k = o->top_k,
        .top_p = o->top_p,
        .min_p = o->min_p,
        .presence = o->presence_penalty,
        .frequency = o->frequency_penalty,
        .logprobs = o->logprobs ? o->top_logprobs : -1,
        .more = o->more,
    };
    janas_sampler_breakers(s->smp, o->breakers);
    if (o->logprobs && !s->lp) {
        s->lp = malloc(LP_RING * sizeof(*s->lp));
        if (!s->lp)
            return -1;
    }
    janas_sampler_set(s->smp, &sp, o->seed);
    return 0;
}

uint64_t janas_llm_session_rng(struct janas_llm_session *s, const uint64_t *set)
{
    if (set)
        janas_sampler_set_rng(s->smp, *set);
    return janas_sampler_rng(s->smp);
}

float janas_llm_session_temperature(struct janas_llm_session *s, float t)
{
    float was = s->o.temperature;
    if (t >= 0.0f) {
        s->o.temperature = t;
        janas_sampler_temperature(s->smp, t);
        mtp_sampled_refresh(s);
    }
    return was;
}

/* the tokens drawn and not returned, from the sampler's current sequence
   alone */
static uint32_t unread_drawn(const struct janas_llm_session *s)
{
    uint32_t from = s->ret > s->seeded_at ? s->ret : s->seeded_at;
    return s->n > from ? s->n - from : 0;
}

int janas_llm_session_set_options(struct janas_llm_session *s,
                                  const struct janas_gen_options *o)
{
    if (!valid_options(s->m, o))
        return -1;
    int was_mtp = s->mtp;
    s->o = *o;
    if (sampler_setup(s) != 0)
        return -1;
    s->seeded_at = s->n;
    s->drng = draft_seed(o->seed);
    /*
     * The MTP block's KV cache has no rows for what ran without it, so a
     * block turned on mid-sequence waits for a reset. Turning the drafts
     * off is not turning the block off: it goes on noting the tokens, which
     * is one pass of one layer and no vocabulary head, and the drafts can
     * come back whenever they are asked for. Reading the two as one thing
     * cost the drafts for good: /spec off zeroed this, /spec on found
     * was_mtp false and n_kv past zero, and nothing drafted again until the
     * conversation was reset (seen on 21 Sep 2026: 25.3 token/s before the
     * switch, 20.6 after, with no draft in between).
     */
    s->mtp = janas_llm_model_has_mtp(s->m) && (was_mtp || s->n_kv == 0);
    if (!s->mtp) {
        s->n_mdraft = 0;
        memset(s->mq_n, 0, sizeof s->mq_n);
    }
    mtp_sampled_refresh(s);
    if (o->draft && !s->dlogits) {
        s->dlogits = malloc((size_t)s->nv * sizeof(float));
        if (!s->dlogits)
            return -1;
    }
    return 0;
}

struct janas_llm_session *
janas_llm_session_create(struct janas_llm_model *m,
                         const struct janas_gen_options *o)
{
    if (!valid_options(m, o))
        return NULL;
    struct janas_llm_session *s = calloc(1, sizeof(*s));
    if (!s)
        return NULL;
    s->m = m;
    s->nv = janas_llm_model_n_vocab(m);
    s->cap = janas_llm_model_n_ctx(m);
    s->hist = malloc((s->cap + MAX_SPEC_K + 2) * sizeof(int32_t));
    s->logits = malloc((size_t)(MAX_SPEC_K + 1) * s->nv * sizeof(float));
    s->hrow = malloc(janas_llm_model_hidden_width(m) * sizeof(float));
    s->smp = janas_sampler_create(s->nv);
    if (o->draft)
        s->dlogits = malloc((size_t)s->nv * sizeof(float));
    if (!s->hist || !s->logits || !s->hrow || !s->smp ||
        (o->draft && !s->dlogits)) {
        janas_llm_session_destroy(s);
        return NULL;
    }
    s->mtp = janas_llm_model_has_mtp(m);
    s->o = *o;
    if (sampler_setup(s) != 0) {
        janas_llm_session_destroy(s);
        return NULL;
    }
    s->drng = draft_seed(o->seed);
    s->retry = AUTO_RETRY_MIN;
    s->pl_persist = 1;
    s->sampled_mtp = sampled_mtp_on(s);
    if (s->sampled_mtp) {
        s->pl_persist = 0;
        s->pl_sig_on = 1;
        s->pl_sig_t = s->o.temperature;
        s->pl_sig_k = s->o.top_k;
        s->pl_sig_p = s->o.top_p;
        s->pl_sig_min = s->o.min_p;
    } else
        planner_load(s);
    return s;
}

void janas_llm_session_destroy(struct janas_llm_session *s)
{
    if (s)
        free(s->dlogits);
    if (!s)
        return;
    if (s->pl_persist)
        planner_save(s);
    ck_drop(s);
    if (janas_llm_model_vocab_owner(s->m) == s) {
        janas_llm_model_set_vocab(s->m, NULL, 0);
        janas_llm_model_set_vocab_owner(s->m, NULL);
    }
    free(s->vocab_set);
    free(s->hist);
    free(s->logits);
    free(s->hrow);
    janas_sampler_destroy(s->smp);
    free(s->lp);
    free(s);
}

void janas_llm_session_reset(struct janas_llm_session *s)
{
    on_seq(s);
    ck_drop(s);
    s->ck_want = 0;
    janas_llm_model_media_drop(s->m, 0); /* the pictures go with it */
    s->dpos_set = 0;
    s->held = 0;
    s->n = s->n_kv = s->ret = s->call_start = 0;
    s->seeded_at = 0;
    s->n_mdraft = 0;
    s->rt_ready = 0;
    memset(s->mq_n, 0, sizeof s->mq_n);
    s->mtp = janas_llm_model_has_mtp(s->m);
    s->draft_conf_set = 0;
    memset(s->lp_pos, 0, sizeof(s->lp_pos));
}

/* A copy of what a session has computed (janas_llm_session_save). */
struct janas_llm_saved {
    int32_t *hist;
    uint32_t n, n_kv;
    struct janas_llm_state *st;  /* the model's state of hist[0 .. n_kv) */
    struct janas_llm_state *dst; /* the drafting model's, or NULL */
    size_t bytes;
};

struct janas_llm_saved *janas_llm_session_save(struct janas_llm_session *s)
{
    on_seq(s);
    /* what was returned, the last token not computed: as after a truncate */
    uint32_t n = s->ret, n_kv = s->n_kv < n ? s->n_kv : n - 1;
    if (n < 2 || n_kv == 0)
        return NULL;
    struct janas_llm_saved *sv = calloc(1, sizeof(*sv));
    if (!sv)
        return NULL;
    sv->n = n;
    sv->n_kv = n_kv;
    sv->hist = malloc(n * sizeof(int32_t));
    sv->st = janas_llm_model_state_save(s->m, n_kv);
    if (!sv->hist || !sv->st) {
        janas_llm_saved_free(sv);
        return NULL;
    }
    memcpy(sv->hist, s->hist, n * sizeof(int32_t));
    sv->bytes =
        sizeof(*sv) + n * sizeof(int32_t) + janas_llm_state_bytes(sv->st);
    /* the drafting model's positions it holds for certain, as far as the
       target's go; without them it reads the conversation again */
    if (s->o.draft && s->dpos_set) {
        uint32_t dn = s->dpos + 1 < n_kv ? s->dpos + 1 : n_kv;
        sv->dst = janas_llm_model_state_save(s->o.draft, dn);
        if (sv->dst)
            sv->bytes += janas_llm_state_bytes(sv->dst);
    }
    return sv;
}

int janas_llm_session_restore(struct janas_llm_session *s,
                              const struct janas_llm_saved *sv)
{
    on_seq(s);
    if (!sv->st || sv->n > s->cap ||
        janas_llm_model_state_load(s->m, sv->st) != 0)
        return -1;
    ck_drop(s); /* the cache is another sequence's now */
    memcpy(s->hist, sv->hist, sv->n * sizeof(int32_t));
    s->n = s->ret = sv->n;
    s->seeded_at = 0; /* a conversation put back: its draws were its own */
    s->n_kv = s->call_start = sv->n_kv;
    s->n_mdraft = 0;
    memset(s->mq_n, 0, sizeof s->mq_n);
    memset(s->lp_pos, 0, sizeof(s->lp_pos));
    s->dpos_set = 0;
    if (sv->dst && s->o.draft &&
        janas_llm_model_state_load(s->o.draft, sv->dst) == 0) {
        s->dpos = janas_llm_state_length(sv->dst) - 1;
        s->dpos_set = 1;
    }
    return 0;
}

uint32_t janas_llm_saved_tokens(const struct janas_llm_saved *sv,
                                const int32_t **tokens, uint32_t *n_kv)
{
    *tokens = sv->hist;
    if (n_kv)
        *n_kv = sv->n_kv;
    return sv->n;
}

size_t janas_llm_saved_bytes(const struct janas_llm_saved *sv)
{
    return sv->bytes;
}

/*
 * On disk: a mark, the version, n, n_kv, whether the drafting model's state
 * follows, the tokens, then the states (janas_llm_state_write).
 */
#define SAVED_MARK 0x56534b4au /* "JKSV" */

int janas_llm_saved_write(const struct janas_llm_session *s,
                          const struct janas_llm_saved *sv, FILE *f)
{
    int draft = sv->dst && s->o.draft;
    uint32_t h[5] = {SAVED_MARK, 1, sv->n, sv->n_kv, (uint32_t)draft};
    if (fwrite(h, sizeof(h), 1, f) != 1 ||
        fwrite(sv->hist, sizeof(int32_t), sv->n, f) != sv->n ||
        janas_llm_state_write(s->m, sv->st, f) != 0 ||
        (draft && janas_llm_state_write(s->o.draft, sv->dst, f) != 0))
        return -1;
    return 0;
}

struct janas_llm_saved *janas_llm_saved_read(const struct janas_llm_session *s,
                                             FILE *f, int tokens_only)
{
    uint32_t h[5];
    if (fread(h, sizeof(h), 1, f) != 1 || h[0] != SAVED_MARK || h[1] != 1 ||
        h[2] < 2 || h[3] == 0 || h[3] >= h[2] || h[2] > s->cap)
        return NULL;
    struct janas_llm_saved *sv = calloc(1, sizeof(*sv));
    if (!sv)
        return NULL;
    sv->n = h[2];
    sv->n_kv = h[3];
    sv->hist = malloc(sv->n * sizeof(int32_t));
    int bad = !sv->hist || fread(sv->hist, sizeof(int32_t), sv->n, f) != sv->n;
    for (uint32_t i = 0; !bad && i < sv->n; i++)
        bad = sv->hist[i] < 0 || (uint32_t)sv->hist[i] >= s->nv;
    if (!bad && !tokens_only) {
        sv->st = janas_llm_state_read(s->m, f);
        bad = !sv->st || janas_llm_state_length(sv->st) != sv->n_kv;
        /* the drafting model's is a help: without it, it reads again */
        if (!bad && h[4] && s->o.draft)
            sv->dst = janas_llm_state_read(s->o.draft, f);
    }
    if (bad) {
        janas_llm_saved_free(sv);
        return NULL;
    }
    sv->bytes = sizeof(*sv) + sv->n * sizeof(int32_t) +
                (sv->st ? janas_llm_state_bytes(sv->st) : 0) +
                (sv->dst ? janas_llm_state_bytes(sv->dst) : 0);
    return sv;
}

void janas_llm_saved_free(struct janas_llm_saved *sv)
{
    if (!sv)
        return;
    free(sv->hist);
    janas_llm_state_free(sv->st);
    janas_llm_state_free(sv->dst);
    free(sv);
}

uint32_t janas_llm_session_computed(const struct janas_llm_session *s)
{
    return s->n_kv;
}

uint32_t janas_llm_session_length(const struct janas_llm_session *s)
{
    return s->ret;
}

uint32_t janas_llm_session_tokens(const struct janas_llm_session *s,
                                  const int32_t **tokens)
{
    *tokens = s->hist;
    return s->ret;
}

int janas_llm_session_truncate(struct janas_llm_session *s, uint32_t n)
{
    on_seq(s);
    if (n > s->ret)
        return -1;
    if (n == s->ret) /* nothing to drop but what nobody has seen */
        return janas_llm_session_append(s, NULL, 0);
    /* the last kept token is the one the next pass starts from: it must not
       count as computed, or its logits would be missing */
    uint32_t kv = n > 0 ? n - 1 : 0;
    int rec = janas_llm_model_recurrent(s->m);
    if (kv < s->n_kv && (rec || !janas_llm_model_rewind_ok(s->m, kv))) {
        /* a recurrent state cannot go back, nor a ring past what it still
           holds: from the checkpoint, when there is one before kv (the
           tokens from it on read again), or for a ring from the start */
        int k = s->n_ck - 1;
        while (k >= 0 && s->ck_n[k] > kv)
            k--;
        if (k >= 0 && janas_llm_model_state_load(s->m, s->ck[k]) == 0)
            kv = s->ck_n[k];
        else if (rec)
            return -1;
        else
            kv = 0;
    }
    ck_drop_from(s, kv); /* what they stand on is no longer there */
    janas_sampler_rewind(s->smp, unread_drawn(s)); /* drawn, never returned */
    if (s->seeded_at > n)
        s->seeded_at = n;
    s->n = s->ret = n;
    janas_llm_model_media_drop(s->m, n); /* pictures past the cut */
    if (s->n_kv > kv)
        s->n_kv = kv;
    if (s->call_start > s->n_kv)
        s->call_start = s->n_kv;
    s->n_mdraft = 0;
    memset(s->mq_n, 0, sizeof s->mq_n);
    if (s->dpos_set && s->dpos >= s->n_kv)
        s->dpos_set = 0; /* the drafting model starts over */
    return 0;
}

void janas_llm_session_stats(const struct janas_llm_session *s,
                             struct janas_gen_stats *st)
{
    *st = s->st;
    st->forced_tokens = janas_sampler_forced(s->smp);
    for (int b = 0; b < CAL_BINS && b < 10; b++) {
        st->cal_tried[b] = (uint32_t)(s->pl.tried[b] + 0.5);
        st->cal_won[b] = (uint32_t)(s->pl.won[b] + 0.5);
    }
}

static int is_stop(const struct janas_gen_options *o, int32_t t)
{
    if (o->eos >= 0 && t == o->eos)
        return 1;
    for (int i = 0; i < o->n_stop; i++)
        if (t == o->stop[i])
            return 1;
    return 0;
}

int janas_llm_session_append(struct janas_llm_session *s, const int32_t *tokens,
                             uint32_t n)
{
    on_seq(s);
    if (s->ret < s->n) {
        /* drop the generated tokens nobody has seen; if the last kept one
           already ran, run it again: its MTP row paired it with a dropped
           token. Each was drawn, so the random sequence goes back as many:
           otherwise a reply cut short with drafts accepted past the cut
           left every later reply of the conversation drawn from other
           numbers than without drafts (1 Oct 2026) */
        janas_sampler_rewind(s->smp, unread_drawn(s));
        s->n = s->ret;
        if (s->seeded_at > s->n)
            s->seeded_at = s->n;
        if (s->n > 0 && s->n_kv > s->n - 1)
            s->n_kv = s->n - 1;
        if (!janas_llm_model_rewind_ok(s->m, s->n_kv))
            s->n_kv = 0;
    }
    if (n == 0)
        return 0;
    if (n > s->cap + 1 - s->n)
        return -1;
    /* a new turn: the passes' costs learned again, on the cache and the
       context as they are now (the drafts' odds are kept) */
    memset(s->pl.t, 0, sizeof(s->pl.t));
    s->pl.chain = 0;
    s->draft_acc_ewma = 0.0f;
    s->draft_acc_seen = 0;
    memcpy(s->hist + s->n, tokens, n * sizeof(int32_t));
    s->n += n;
    s->ret = s->n;
    s->n_mdraft = 0; /* they followed the old last token */
    memset(s->mq_n, 0, sizeof s->mq_n);
    s->draft_conf_set = 0;
    if (s->mtp)
        janas_llm_mtp_note_tokens(s->m, tokens, n);
    return 0;
}

/* Adaptive draft chain (blockspec R59): stop a draft chain once its
   cumulative confidence falls below 0.7 (JANAS_DRAFT_MIN_CONF or
   BLOCKSPEC_DRAFT_MIN_CONF overrides; 0 restores the planner alone).
   blockspec's shorter-prompt 0.2 default was tried in R62: the longer chains
   enlarged the expert union and slowed plan/code/prose, and the edit greedy
   text changed with the block size, so 0.7 stays the default. JANAS_DRAFT_CHAIN_K
   caps the drafts in a pass (default 4: blockspec's W=5 block including the
   accepted token). */
static float adaptive_draft_conf(struct janas_llm_session *s)
{
    if (!s->draft_conf_set) {
        const char *e = getenv("JANAS_DRAFT_MIN_CONF");
        if (!e || !*e)
            e = getenv("BLOCKSPEC_DRAFT_MIN_CONF");
        int fixed = e && *e;
        float mc = fixed ? (float)atof(e) : 0.7f;
        if (!(mc > 0.0f))
            mc = 0.0f;
        s->draft_min_conf = mc;
        int lim = 4;
        const char *ck = getenv("JANAS_DRAFT_CHAIN_K");
        int fixed_k = ck && atoi(ck) > 0;
        if (fixed_k)
            lim = atoi(ck);
        s->draft_chain_k = lim > 0 ? lim : 4;
        const char *ad = getenv("JANAS_DRAFT_ADAPT");
        s->draft_adapt = !ad || !*ad ? 1 : atoi(ad) != 0;
        s->draft_conf_fixed = fixed;
        s->draft_chain_fixed = fixed_k;
        s->draft_conf_set = 1;
    }
    if (!s->draft_adapt || s->draft_conf_fixed ||
        s->o.temperature <= 0.05f || s->draft_acc_seen < 4)
        return s->draft_min_conf;
    /* Sampling only: with a high recent acceptance the longer chain is
       worth verifying (lower cutoff, at most the usual 4 drafts); with low
       acceptance stop sooner so a failed block reads fewer experts. */
    float a = s->draft_acc_ewma;
    if (a >= 0.65f) {
        float t = (a - 0.65f) / 0.25f;
        if (t > 1.0f)
            t = 1.0f;
        return 0.70f - 0.20f * t;
    }
    float t = (0.65f - a) / 0.20f;
    if (t > 1.0f)
        t = 1.0f;
    return 0.70f + 0.12f * t;
}

static int adaptive_draft_chain_k(struct janas_llm_session *s)
{
    int k = s->draft_chain_k;
    if (s->draft_adapt && !s->draft_chain_fixed &&
        s->o.temperature > 0.05f && s->draft_acc_seen >= 4 &&
        s->draft_acc_ewma < 0.45f && k > 3)
        k = 3;
    return k;
}

/* an MTP block's rows after each block of a group
 * (janas_llm_model_forward_group) */
static int group_mtp(void *ctx, uint32_t row0, uint32_t nb)
{
    struct janas_llm_session *s = ctx;
    uint32_t p = s->n_kv + row0;
    return s->mtp ? janas_llm_mtp_forward(s->m, s->hist + p + 1,
                                          janas_llm_model_hidden(s->m), nb, p,
                                          NULL, 0)
                  : 0;
}

int janas_llm_session_prefill_step(struct janas_llm_session *s)
{
    on_seq(s);
    if (s->held) { /* read already, in a step of several */
        s->held = 0;
        return s->n_kv + 1 < s->n ? 1 : 0;
    }
    struct janas_llm_model *m = s->m;
    double t0 = now();
    if (s->n_kv + 1 < s->n) {
        uint32_t p = s->n_kv, b = s->n - 1 - p;
        uint32_t most = janas_llm_model_max_block(m);
        /* several blocks layer by layer, where the model reads its experts
           fewer times so (janas_llm_model_forward_group) */
        uint32_t gmax = janas_llm_model_group_max(m), g = b < gmax ? b : gmax;
        int gr = 1;
        if (g > most && (g = ck_cut(s, p, g)) > most)
            gr = janas_llm_model_forward_group(m, s->hist + p, g, p, s->logits,
                                               group_mtp, s);
        if (gr < 0)
            return -1;
        if (gr == 0) {
            b = g;
            if (getenv("JANAS_GPU_VERBOSE"))
                fprintf(stderr, "prefill group ok n=%u pos=%u %.2fs\n", g, p,
                        now() - t0);
        } else {
            if (b > most)
                b = most;
            b = janas_llm_model_media_cut(m, p, b);
            b = ck_cut(s, p, b);
            double f0 = now();
            if (janas_llm_model_forward(m, s->hist + p, b, p, s->logits, 0) !=
                0)
                return -1;
            double f1 = now();
            /* the MTP block's rows: token t_{i+1} with hidden state h_i, at
               position i, so its attention sees the whole sequence */
            if (s->mtp && janas_llm_mtp_forward(m, s->hist + p + 1,
                                                janas_llm_model_hidden(m), b, p,
                                                NULL, 0) != 0)
                return -1;
            if (getenv("JANAS_GPU_VERBOSE"))
                fprintf(stderr,
                        "prefill block n=%u pos=%u fwd %.2fs mtp %.2fs\n", b,
                        p, f1 - f0, now() - f1);
        }
        s->call_start = p;
        s->n_kv += b;
        s->st.prompt_tokens += b;
        ck_take(s);
    }
    s->st.prefill_seconds += now() - t0;
    return s->n_kv + 1 < s->n ? 1 : 0;
}

int janas_llm_session_prefill(struct janas_llm_session *s)
{
    int r;
    while ((r = janas_llm_session_prefill_step(s)) > 0)
        ;
    return r;
}

int janas_llm_session_bias(struct janas_llm_session *s, const int32_t *ids,
                           const float *bias, uint32_t n)
{
    return janas_sampler_bias(s->smp, ids, bias, n);
}

void janas_llm_session_filter(struct janas_llm_session *s,
                              const struct janas_sample_filter *f)
{
    janas_sampler_filter(s->smp, f);
}

void janas_llm_session_mark(struct janas_llm_session *s)
{
    janas_sampler_mark(s->smp);
}

int janas_llm_session_logprob(const struct janas_llm_session *s, uint32_t pos,
                              struct janas_token_lp *lp)
{
    if (!s->lp || s->lp_pos[pos % LP_RING] != pos + 1)
        return -1;
    *lp = s->lp[pos % LP_RING];
    return 0;
}

/* The token at position at, from its row of logits; -1 when the filter
   allows none. */
static int32_t sample(struct janas_llm_session *s, const float *lg, uint32_t at)
{
    struct janas_token_lp *lp = s->lp ? &s->lp[at % LP_RING] : NULL;
    int32_t t = janas_sampler_pick(s->smp, lg, lp);
    if (lp)
        s->lp_pos[at % LP_RING] = t >= 0 && s->o.logprobs ? at + 1 : 0;
    return t;
}

static int32_t sample_spec(struct janas_llm_session *s, const float *lg,
                           uint32_t at, int32_t draft, const int32_t *q_ids,
                           const float *q_probs, uint32_t q_n, int *accepted)
{
    struct janas_token_lp *lp = s->lp ? &s->lp[at % LP_RING] : NULL;
    int32_t t = janas_sampler_pick_spec(s->smp, lg, lp, draft, q_ids, q_probs,
                                        q_n, accepted);
    if (lp)
        s->lp_pos[at % LP_RING] = t >= 0 && s->o.logprobs ? at + 1 : 0;
    return t;
}

/*
 * Drafts from a second model. It keeps its own KV cache, and the tokens it
 * has processed are a prefix of the history: the drafts the target accepted
 * were its own, so their KV is right, and only the token the target chose
 * for itself is new to it. So a round costs exactly k of its passes, the
 * first of which is also the catch-up.
 *
 * Returns how many drafts were written, and the seconds one of its passes
 * cost (smoothed by the caller).
 */
static int draft_step(struct janas_llm_session *s, uint32_t pos, int k,
                      int32_t *draft, double *cost, int *cost_n)
{
    struct janas_llm_model *d = s->o.draft;
    uint32_t nv = s->nv;
    int n = 0;
    double spent = 0;
    /*
     * Only passes over one token are counted towards what a draft costs.
     * Catching up on several at once happens when the planner has been
     * refusing drafts, and charging that to the one draft that follows made
     * the refusal feed itself: the first catch-up is the whole prompt, so
     * the first draft looked to cost a hundred milliseconds and no draft was
     * ever worth it again.
     */
    *cost_n = 0;
    /* whatever the drafting model has not seen yet, up to and including the
       token at pos: normally one, the target's own choice of last round */
    uint32_t from = s->dpos_set ? s->dpos + 1 : 0;
    if (from > pos)
        from = pos; /* its KV went past the history: rewrite from here */
    uint32_t most = janas_llm_model_max_block(d);
    for (uint32_t i = from; i <= pos; i += most) {
        uint32_t b = pos - i + 1;
        if (b > most)
            b = most;
        double t0 = now();
        if (janas_llm_model_forward(d, s->hist + i, b, i, s->dlogits, 0) != 0)
            return -1;
        double dt = now() - t0;
        if (b == 1) {
            spent += dt;
            ++*cost_n;
        }
    }
    s->dpos = pos;
    s->dpos_set = 1;
    while (n < k) {
        int32_t best = 0;
        for (uint32_t v = 1; v < nv; v++)
            if (s->dlogits[v] > s->dlogits[best])
                best = (int32_t)v;
        draft[n++] = best;
        if (n == k)
            break;
        double t0 = now();
        if (janas_llm_model_decode(d, best, pos + (uint32_t)n, s->dlogits) != 0)
            return -1;
        spent += now() - t0;
        ++*cost_n;
        s->dpos = pos + (uint32_t)n;
    }
    *cost = spent;
    return n;
}

int janas_llm_session_next(struct janas_llm_session *s, int32_t *token);

static int session_decode(struct janas_llm_session *s, int32_t *token)
{
    struct janas_llm_model *m = s->m;
    const struct janas_gen_options *o = &s->o;
    uint32_t nv = s->nv, pos = s->n - 1;
    double t0 = now();
    int drafts_wanted = o->spec_mode == JANAS_SPEC_MTP;
    int plan = s->mtp && drafts_wanted && o->spec_auto;
    float adaptive_conf = s->mtp && drafts_wanted ? adaptive_draft_conf(s)
                                                  : 0.0f;
    int adaptive = adaptive_conf > 0.0f;
    int chain_k = drafts_cap(m, o->spec_k);
    int adapt_k = adaptive ? adaptive_draft_chain_k(s) : 0;
    if (adaptive && chain_k > adapt_k)
        chain_k = adapt_k;
    int32_t block[MAX_SPEC_K + 1];
    block[0] = s->hist[pos];
    int nd = 0;
    /*
     * spec_auto needs the cost of a plain pass to compare the drafts with,
     * and it must be a pass of the same work: one in AUTO_PROBE makes no
     * draft, so the baseline follows the context as it grows and the cache
     * as it changes. Measured once at the start of a session, as it was, it
     * was the cost of the shortest context and the warmest cache, and the
     * comparison leaned against the drafts for the rest of the session.
     * Only where the drafts come from the text itself: with an MTP block
     * the planner decides how many to use and this judgement never runs.
     */
    int probe =
        !adaptive && o->spec_auto && !plan &&
        (s->single_cost == 0 || s->st.passes - s->single_at >= AUTO_PROBE);
    /* drafting again after a spell without it: what was learned then was
       learned of other work, and judging on it is how the drafts used to
       switch themselves off for good */
    int can_draft = o->spec_mode != JANAS_SPEC_OFF && s->off_left == 0;
    if (can_draft && !s->could_draft) {
        s->spec_cost = s->gain = 0;
        s->spec_seen = 0;
        s->strikes = 0;
        /* and the planner's table of pass costs: those were measured before
           the pause, and the machine has moved since - the expert cache
           warms as a conversation goes on, so a plain pass timed now against
           a block pass timed then is no comparison at all. Left as they
           were, the drafts came back about one time in three (seven runs of
           the sequence on 21 Sep 2026). */
        memset(s->pl.t, 0, sizeof(s->pl.t));
        s->pl.chain = 0;
    }
    s->could_draft = can_draft;
    /* drafts that are copied or predicted by another model: both are judged
       on the rate at which each position has been surviving, and one pass in
       sixteen drafts anyway, because refusing every draft would stop those
       counts from ever moving again */
    int copies =
        o->spec_mode == JANAS_SPEC_LOOKUP || o->spec_mode == JANAS_SPEC_DRAFT;
    if (o->spec_mode == JANAS_SPEC_LOOKUP && s->off_left == 0 && !probe) {
        nd = lookup_draft(s->hist, s->n, drafts_cap(m, o->spec_k), block + 1);
        if (nd > 0) {
            int want = plan_lookup(&s->pl, nd, 0.0);
            if (!want && s->st.passes % 16 == 0)
                want = 1;
            nd = want;
        }
    }
    if (o->spec_mode == JANAS_SPEC_DRAFT && s->off_left == 0 && !probe) {
        int want = plan_lookup(&s->pl, drafts_cap(m, o->spec_k), s->pl.dcost);
        if (!want && s->st.passes % 16 == 0)
            want = 1;
        if (want > 0) {
            double spent = 0;
            int cost_n = 0;
            int got = draft_step(s, pos, want, block + 1, &spent, &cost_n);
            if (got < 0)
                return -1;
            nd = got;
            s->st.draft_seconds += spent;
            if (cost_n > 0) {
                double per = spent / cost_n;
                s->pl.dcost = s->pl.dcost ? 0.8 * s->pl.dcost + 0.2 * per : per;
            }
        }
    }
    if (s->mtp && drafts_wanted && s->off_left == 0 && !probe) {
        if (adaptive) {
            nd = s->n_mdraft;
            if (nd > chain_k)
                nd = chain_k;
        } else {
            nd = plan ? plan_drafts(&s->pl, s->msurv,
                                    drafts_cap(m, s->n_mdraft))
                      : s->n_mdraft;
            if (plan && nd == 0 && s->n_mdraft > 0 &&
                s->st.passes % 16 == 0)
                nd = 1;
        }
        memcpy(block + 1, s->mdraft, (size_t)nd * sizeof(int32_t));
    }
    if ((uint32_t)nd > s->cap - s->n)
        nd = (int)(s->cap - s->n); /* the context ends */
    if (s->off_left > 0) {
        s->off_left--;
        s->st.auto_off_passes++;
    }
    double tp = now();
    if (janas_llm_model_forward(m, block, (uint32_t)nd + 1, pos, s->logits,
                                1) != 0)
        return -1;
    double dt = now() - tp;
    /* what the planner and spec_auto learn: the pass without its waits for
       the disk, and nothing from a pass the tuner ran on an alternative it
       was trying. In a new conversation it tries each configuration in turn
       on the passes of 2 to 16 tokens, those that verify the drafts, and
       learned from the slow ones (279-357 ms a pass where its choice takes
       50), the planner refused the drafts: Qwen3-Next-80B-A3B wrote a reply
       of 64 tokens with 4 drafts at 24.7 token/s, where janas-bench, its
       configuration forced, wrote with drafts at 34.8 (21 Oct 2026). The
       statistics keep the time as it was. */
    double cost = janas_llm_model_pass_seconds(m);
    int learn = cost > 0;
    s->call_start = pos;
    s->st.passes++;
    /* accept the drafts the model would have produced, then its token; a
       stop token ends the pass (and is never counted as accepted) */
    int acc = 0;
    int32_t t;
    if (s->sampled_mtp) {
        for (;;) {
            if (acc < nd) {
                int accepted = 0;
                double ts = now();
                t = sample_spec(s, s->logits + (size_t)acc * nv, s->n,
                                block[acc + 1], s->mq_ids[acc],
                                s->mq_probs[acc], s->mq_n[acc], &accepted);
                s->st.sample_seconds += now() - ts;
                if (t < 0)
                    return -1;
                if (accepted && !is_stop(o, t)) {
                    s->hist[s->n++] = t;
                    acc++;
                    continue;
                }
                break;
            }
            double ts = now();
            t = sample(s, s->logits + (size_t)acc * nv, s->n);
            s->st.sample_seconds += now() - ts;
            if (t < 0)
                return -1;
            break;
        }
    } else {
        for (;;) {
            double ts = now();
            t = sample(s, s->logits + (size_t)acc * nv, s->n);
            s->st.sample_seconds += now() - ts;
            if (t < 0)
                return -1; /* the filter allows nothing: a broken grammar */
            if (acc < nd && t == block[acc + 1] && !is_stop(o, t)) {
                s->hist[s->n++] = t;
                acc++;
                continue;
            }
            break;
        }
    }
    s->hist[s->n++] = t;
    s->n_kv = pos + (uint32_t)acc + 1;
    s->st.new_tokens += (uint32_t)acc + 1;
    int settling_now = janas_llm_model_settling(s->m);
    if (nd > 0 && !settling_now) {
        float frac = (float)acc / (float)nd;
        if (s->draft_acc_seen == 0)
            s->draft_acc_ewma = frac;
        else
            s->draft_acc_ewma = 0.9f * s->draft_acc_ewma + 0.1f * frac;
        if (s->draft_acc_seen < 1000000)
            s->draft_acc_seen++;
    }
    for (int i = 0; i < nd; i++) {
        s->st.pos_tried[i]++;
        s->st.pos_won[i] += i < acc;
    }
    if (!settling_now) {
        s->st.pass_count[nd + 1]++;
        s->st.pass_seconds[nd + 1] += dt;
    }
    if ((plan || copies) && !settling_now && learn) {
        double *tt = &s->pl.t[nd + 1];
        *tt = *tt > 0 ? 0.8 * *tt + 0.2 * cost : cost;
    }
    if (o->spec_mode == JANAS_SPEC_DRAFT && nd > 0)
        /* the drafts the target took were the drafting model's own, so its
           KV holds for them; the last one it never fed back to itself */
        s->dpos = pos + (uint32_t)(acc < nd ? acc : nd - 1);
    if (copies && nd > 0 && !settling_now) {
        for (int i = 0; i < nd; i++) {
            s->pl.lk_tried[i] += 1;
            s->pl.lk_won[i] += i < acc;
        }
        if (s->pl.lk_tried[0] >= LK_WINDOW)
            for (int i = 0; i < MAX_SPEC_K; i++) {
                s->pl.lk_tried[i] *= 0.5;
                s->pl.lk_won[i] *= 0.5;
            }
    }
    /* what a draft of that guessed chance was worth, whoever asked for it:
       the planner only learns about the bins it tries, so drafts made under
       a fixed threshold teach it too */
    for (int i = 0; i < nd; i++) {
        s->pl.tried[cal_bin(s->msurv[i])] += 1;
        s->pl.won[cal_bin(s->msurv[i])] += i < acc;
    }
    /* a pass run while the expert cache is still filling in the background
       measures the disk, not the drafts: it teaches nothing */
    int settling = settling_now;
    if (nd > 0) {
        s->st.spec_passes++;
        s->st.drafted += (uint32_t)nd;
        s->st.accepted += (uint32_t)acc;
        if (!settling && learn) {
            s->spec_cost =
                s->spec_cost ? 0.8 * s->spec_cost + 0.2 * cost : cost;
            s->gain = s->gain ? 0.8 * s->gain + 0.2 * (acc + 1) : acc + 1;
            s->spec_seen++;
        }
        /* worth it only if tokens per second beat single passes, and only
           on evidence fresh enough to be about the same work (see above) */
        if (o->spec_auto && !plan && !adaptive && !settling &&
            s->single_cost > 0 && s->spec_seen >= AUTO_WARM &&
            s->st.passes - s->single_at <= AUTO_FRESH) {
            if (s->gain / s->spec_cost < AUTO_MARGIN / s->single_cost) {
                if (++s->strikes >= AUTO_STRIKES) {
                    s->off_left = s->retry;
                    s->retry = s->retry * 2 > AUTO_RETRY_MAX ? AUTO_RETRY_MAX
                                                             : s->retry * 2;
                    s->strikes = 0;
                }
            } else {
                s->strikes = 0;
                s->retry = AUTO_RETRY_MIN;
            }
        }
    } else if (settling || !learn) {
        /* nothing learned while the cache fills, nor from a try */
    } else {
        s->single_cost =
            s->single_cost ? 0.8 * s->single_cost + 0.2 * cost : cost;
        s->single_at = s->st.passes;
    }
    /* the MTP rows of the new tokens always (the block's KV cache must stay
       complete for later turns), drafts only when generation goes on */
    if (s->mtp) {
        struct mtp_sample msc = {.rng = s->drng,
                                 .p = {.temperature =
                                           o->temperature * MTP_DRAFT_TEMP_SCALE,
                                       .top_k = o->top_k,
                                       .top_p = o->top_p,
                                       .min_p = o->min_p},
                                 .cap = SPEC_Q_CAP,
                                 .q_ids = &s->mq_ids[0][0],
                                 .q_probs = &s->mq_probs[0][0],
                                 .q_n = s->mq_n};
        int k = adaptive
                    ? chain_k
                    : (plan ? drafts_cap(m, o->spec_k) : o->spec_k);
        float min_conf = adaptive ? adaptive_conf : o->spec_min_conf;
        if (mtp_step(m, s->hist, pos, (uint32_t)acc, k,
                     s->off_left == 0 && !is_stop(o, t), min_conf,
                     plan && !adaptive ? &s->pl : NULL,
                     s->sampled_mtp ? &msc : NULL, o, s->hrow, s->mdraft,
                     s->msurv, &s->n_mdraft) != 0)
            return -1;
        if (s->sampled_mtp)
            s->drng = msc.rng;
    }
    s->st.decode_seconds += now() - t0;
    *token = s->hist[s->ret++];
    return 0;
}

int janas_llm_session_next(struct janas_llm_session *s, int32_t *token)
{
    on_seq(s);
    if (s->ret < s->n) {
        *token = s->hist[s->ret++];
        return 0;
    }
    if (s->n == 0)
        return -1;
    if (s->n > s->cap)
        return 1;
    if (janas_llm_session_prefill(s) != 0)
        return -1;
    uint64_t io0 = 0;
    double wait0 = 0;
    janas_llm_model_io_stats(s->m, &io0, &wait0);
    const int elevate =
        s->rt_ready && !janas_llm_model_settling(s->m);
    if (elevate)
        janas_scoped_priorities_enter();
    int r = session_decode(s, token);
    if (elevate)
        janas_scoped_priorities_leave();
    uint64_t io1 = 0;
    double wait1 = 0;
    janas_llm_model_io_stats(s->m, &io1, &wait1);
    s->rt_ready =
        io1 - io0 < (1u << 20) && wait1 - wait0 < 0.005;
    return r;
}

int janas_llm_generate(struct janas_llm_model *m, const int32_t *prompt,
                       uint32_t n_prompt, uint32_t max_new,
                       const struct janas_gen_options *o, int32_t *out,
                       struct janas_gen_stats *st)
{
    memset(st, 0, sizeof(*st));
    if (n_prompt == 0)
        return -1;
    struct janas_llm_session *s = janas_llm_session_create(m, o);
    if (!s)
        return -1;
    int produced = 0;
    if (janas_llm_session_append(s, prompt, n_prompt) != 0)
        produced = -1;
    while (produced >= 0 && (uint32_t)produced < max_new) {
        int r = janas_llm_session_next(s, &out[produced]);
        if (r < 0)
            produced = -1;
        if (r != 0)
            break;
        if (is_stop(o, out[produced++]))
            break;
    }
    janas_llm_session_stats(s, st);
    if (produced >= 0)
        st->new_tokens = (uint32_t)produced;
    janas_llm_session_destroy(s);
    return produced;
}

void janas_llm_session_set_seq(struct janas_llm_session *s,
                               struct janas_seq *seq)
{
    s->seq = seq;
}

/* janas_llm_sessions_step and janas_llm_sessions_advance: give, whether a
   token drawn is handed back here (and a session holding one is given it)
   or left in its history for janas_llm_session_next to hand back */
static int step(struct janas_llm_session **ss, int n, int32_t *tokens,
                int *status, int give)
{
    if (n < 1)
        return -1;
    struct janas_llm_model *m = ss[0]->m;
    uint32_t most = janas_llm_model_max_block(m), rows = 0;
    struct janas_llm_part *p = malloc((size_t)n * sizeof(*p));
    int *which = malloc((size_t)2 * n * sizeof(int)), np = 0;
    float *lg = NULL;
    int rc = -1;
    if (!p || !which || !janas_llm_model_parts_ok(m))
        goto out;
    double t0 = now();
    /* what each session asks of the pass: nothing (a token it holds, a full
       context), a block of its prompt, or the rest of its prompt with its
       next token - the last token of a prompt read with the block before
       it: the same bits as apart */
    for (int i = 0; i < n; i++) {
        struct janas_llm_session *s = ss[i];
        status[i] = -1;
        tokens[i] = -1;
        if (s->m != m)
            goto out;
        if (s->ret < s->n) {
            if (give) {
                tokens[i] = s->hist[s->ret++];
                status[i] = 0;
            } else {
                status[i] = 0; /* janas_llm_session_next has it */
            }
            continue;
        }
        if (s->n == 0)
            continue; /* -1: nothing to go on from */
        if (s->n > s->cap) {
            status[i] = 1;
            continue;
        }
        uint32_t left = most - rows, rest = s->n - s->n_kv;
        if (!left) {
            status[i] = 2; /* its turn in the next step */
            continue;
        }
        uint32_t take = ck_cut(s, s->n_kv, rest <= left ? rest : left);
        p[np] = (struct janas_llm_part){
            .seq = s->seq ? s->seq : janas_llm_model_seq_own(m),
            .tokens = s->hist + s->n_kv,
            .n = take,
            .pos0 = s->n_kv};
        rows += p[np].n;
        which[np] = i;
        which[n + np++] = take == rest; /* its token comes out of it */
    }
    if (np) {
        lg = malloc((size_t)np * ss[0]->nv * sizeof(float));
        if (!lg ||
            janas_llm_model_forward_parts(m, p, (uint32_t)np, lg, 0) != 0)
            goto out;
    }
    double dt = now() - t0;
    for (int k = 0; k < np; k++) {
        struct janas_llm_session *s = ss[which[k]];
        int i = which[k];
        s->mtp = 0; /* its MTP block's rows are not run here */
        s->n_mdraft = 0;
        s->call_start = p[k].pos0;
        s->n_kv = p[k].pos0 + p[k].n;
        if (!which[n + k]) { /* a block of its prompt */
            s->st.prompt_tokens += p[k].n;
            s->st.prefill_seconds += dt;
            ck_take(s);
            s->held = !give;
            status[i] = 2;
            continue;
        }
        s->st.prompt_tokens += p[k].n - 1;
        double ts = now();
        int32_t t = sample(s, lg + (size_t)k * s->nv, s->n);
        s->st.sample_seconds += now() - ts;
        if (t < 0)
            goto out; /* the filter allows nothing: a broken grammar */
        s->hist[s->n++] = t;
        s->st.new_tokens++;
        s->st.passes++;
        s->st.decode_seconds += dt;
        if (give)
            tokens[i] = s->hist[s->ret++];
        status[i] = 0;
    }
    rc = 0;
out:
    free(lg);
    free(p);
    free(which);
    return rc;
}

int janas_llm_sessions_step(struct janas_llm_session **ss, int n,
                            int32_t *tokens, int *status)
{
    return step(ss, n, tokens, status, 1);
}

int janas_llm_sessions_advance(struct janas_llm_session **ss, int n,
                               int *status)
{
    int32_t stack[64], *tk = n <= 64 ? stack : malloc((size_t)n * 4);
    if (!tk)
        return -1;
    int r = step(ss, n, tk, status, 0);
    if (tk != stack)
        free(tk);
    return r;
}
