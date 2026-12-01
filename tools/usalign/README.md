# US-align runtime

`USalign` is compiled from the official [pylelab/USalign](https://github.com/pylelab/USalign)
source and is used for sequence-independent RNA TM-score evaluation. The evaluator invokes:

```text
USalign predicted.pdb reference.pdb -mol RNA -atom <representative atom>
```

The score normalized by Structure 2 (the experimental reference) is persisted. To rebuild,
clone the upstream repository into `tools/usalign-source` and compile `USalign.cpp` with a
C++ compiler. The executable path can be overridden with `USALIGN_PATH`.
