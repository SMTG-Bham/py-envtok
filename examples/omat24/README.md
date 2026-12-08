# OMat24 examples

Choose the bundled sample to try native ASE-LMDB ingestion immediately. The
larger examples use an existing local OMat24 1M archive.

| Example | Input | Purpose |
|---|---|---|
| [Compression demonstration](compression-demo/README.md) | 1,024 structures sampled from a local OMat24 archive | Measured compression, coverage and random comparisons |
| [MACE training comparison](compression-demo/training.md) | 823 training structures and 201 parent-disjoint holdouts | Full-pool, compressed and random-subset training with three model seeds |
| [Small sample](small-sample/README.md) | 32 bundled structures; no archive needed | Fast ingestion, tokenisation and export example; no compression |
| [Full-dataset configuration](omat24.yaml) | Your native OMat24 shards | Template for larger runs; edit source paths, revision and resources |

On the ordered archive sample of small cells, T=100 retained 5,077 of 6,705
atoms and covered all fitted classes and required presence signatures. The
training comparison holds out 201 parent materials before fitting new covers.
