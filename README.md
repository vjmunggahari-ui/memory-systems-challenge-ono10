# Memory Systems Challenge — memeval retrieval

[![Bounty](https://make.fun/badge/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7.svg)](https://make.fun/bounty/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7)
[![Rank](https://make.fun/badge/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7/vjmunggahari-ui/memory-systems-challenge-ono10/rank.svg)](https://make.fun/bounty/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7)
[![Reward](https://make.fun/badge/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7/vjmunggahari-ui/memory-systems-challenge-ono10/reward.svg)](https://make.fun/bounty/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7)

A memory retrieval system for the [memeval](https://github.com/bqx619/memory-eval)
harness, built for make.fun's "Memory Systems Challenge: Beat the Baselines on
memeval" bounty. One case in, one ranked list of evidence ids out — no model
calls, no network, fully deterministic, pure Node 22 stdlib.

## How it works

1. **Eligibility filter** — the gold rule's hard conditions, applied first:
   the asking user's own events only; not superseded/archived, not resolved,
   not an open question, not pinned, scope not `user:universal`, and scope
   sharing a domain with the query. This alone settles the empty-evidence
   cases and prunes the candidate set hard.
2. **Hybrid ranking** over the eligible set: BM25 over content plus a boosted
   `canonical_name`/`aliases` field, query-term coverage, fuzzy matching
   (prefix + edit distance for typos), a boost for the successor of a
   strongly-matching superseded event (supersession chains), and a boost for
   events linked via `participants` to a strong candidate (relation
   expansion).
3. **Confidence gate**: when the best candidate shows no real evidence for
   the query, the answer is `[]` — the empty result is worth 27 of 100
   points, so guessing there loses more than it gains.
4. **Read-back self-check**: the written output is re-read and validated
   (JSON array, at most `top_k`, no repeats, every id an event of the case)
   before the run returns; any failure falls back to `[]`.

## Run it

```sh
node main.ts                # reads /input/<id>.in, writes /output/<id>.out
node main.ts <input> <output>
```

One case per run, under 0.9 s wall including startup. Deterministic: two
runs on the same case write the same bytes.

## Dev-set score (77 public cases)

Measured locally with the kit's checker (see the build report for the full
table). Baseline comparison on the same set: `null`, `recent`, plain BM25.

## License

MIT — see [LICENSE](LICENSE).
