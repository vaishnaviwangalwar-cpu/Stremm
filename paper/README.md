# Paper

`stremm.tex` is written for the IEEE Transactions style (`\documentclass[journal]{IEEEtran}`).
`stremm.pdf` is a compiled draft.

## Build

The official `IEEEtran.cls` is not included. Overleaf and standard TeX distributions provide it.

```bash
pip install -e ".[dev]"
python paper/make_tables.py        # writes paper/tables.tex and paper/numbers.tex from results/
cd paper && pdflatex stremm && pdflatex stremm
```

Every table and every number in the text comes from `make_tables.py`, which reads
`results/pilot/runs.jsonl` and `benchmarks/*.json`. If you rerun the experiments, regenerate the
tables and the text updates itself.

## Before submitting (search the .tex for `\todo{`)

1. Authors, affiliations, e-mail, funding and acknowledgements.
2. Repository URL and an archived release DOI (for example from a Zenodo release of the GitHub repo).
3. `CITE NEEDED`: references for shadow deployment, canary release, and champion-challenger practice.
4. References marked `verify`: I wrote them from memory; check each against the source.
5. Software versions and hardware used for the latency benchmark (Appendix).
6. Pick the venue and follow its template and page limit. The text is about six pages in a
   two-column layout.

## What would make the paper stronger (see the Discussion section)

* A benchmark where blind retraining does real harm (label-noise bursts, poisoned data). Without
  it the paper cannot show that the validation step earns its recovery cost.
* At least one real tabular stream and one non-tabular stream.
* More seeds, and out-of-sample evaluation of the two design changes that were made after the
  first pilot.
