"""Benchmarks: do models trained on elynx data work on other data? Plan: issue #79.

Shared tools (T0, issue #80): :mod:`.elasticc` turns ELAsTiCC's training set into elynx's
Parquet layout, :mod:`.classes` maps elynx classes to ELAsTiCC classes, :mod:`.features` computes
light-curve features, :mod:`.config` reads the run file and :mod:`.report` writes the results.
"""
