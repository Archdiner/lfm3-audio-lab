# Vendored AudioFC harness

Source: https://github.com/Liquid4All/audio-fc at commit `14871d48c967ee2adff5ffff497bb8bb1329aa25`
(Apache-2.0, see `LICENSE`).

`audio_fc/interaction.py` and `audio_fc/scoring.py` are byte-identical copies of upstream
`src/audio_fc/`. `tests/test_track3.py` pins their sha256. `audio_fc/__init__.py` is empty instead
of upstream's re-export module, because upstream's re-exports pull in `run.py`
(`itertools.batched`, Python 3.12+) and the Barge containers run Python 3.11.

| File | sha256 |
| --- | --- |
| `audio_fc/interaction.py` | `207d8a4c7c6b57c18a869bc1419638e2e13831d508d3e0c6d863de1df61d8905` |
| `audio_fc/scoring.py` | `cf17ae139992f98678961422ec434d0f574c04b022770845fc8f861cbf7d0513` |
