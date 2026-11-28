# Inkling-2-Mini routing analysis

Scripts behind the numbers in `docs/superpowers/specs/2026-11-28-inkling2-engine-design.md` section 3.
They read the galaxy JSON on the T440 (`/data/www/cesarops/moehist/galaxy/data/inkling-2-mini.json`);
slots follow llama.cpp's cache slots (0-23 pass 1, 24-35 pass 2 of layers 6-17, 36-47 pass 3).

- `galaxy_concentration.py`: experts needed for 50/80/90/95% of picks per slot.
- `galaxy_pairing.py`: which slots route alike (histogram cosine and per-token overlap); window reuse.
- `galaxy_loop_reuse.py`: per-token expert reuse across the 3 loop passes (59-token replay).
- `galaxy_static_placement.py`: GPU hit share of a static resident set ranked by expected uses per token.
- `gguf_types.ps1`: GGUF header reader (metadata + tensor-type census), PowerShell, no Python needed.
