# png-squeeze v3a — Zopfli-lite DP

[![make.fun](https://make.fun/badge/png-squeeze-01-run-20261127.svg)](https://make.fun/bounty/png-squeeze-01-run-20261127)
[![reward](https://make.fun/badge/png-squeeze-01-run-20261127/ayangg88/png-squeeze-01-run-20261127-v3a/reward.svg)](https://make.fun/bounty/png-squeeze-01-run-20261127)

A lossless PNG squeezer for the make.fun bounty
[png-squeeze-01-run-20261127](https://make.fun/bounty/png-squeeze-01-run-20261127):
it decodes each 1280x720 screenshot, picks the smallest colour form
(palette with count / luminance / nearest-neighbour orderings, grey,
grey+alpha, RGB, RGBA, or a single-value tRNS key), chooses per-row PNG
filters with a fast entropy screen, then compresses with a custom
DEFLATE encoder — hash-chain lazy LZ77 plus one forward-DP optimal parse
with exact bit costs and iterated dynamic Huffman tables in 64 KiB
blocks — falling back to the best zlib stream per image. Node stdlib
only, deterministic, no clock, no randomness: two runs write identical
bytes.

Referral code: `ye9vf8mj`
