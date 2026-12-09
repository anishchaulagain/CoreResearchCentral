# TACL 2021 (LaTeX)

Style files for *Transactions of the Association for Computational Linguistics*, version `tacl2021v1` (15 Dec. 2021).

| File | Purpose |
|---|---|
| `tacl2021v1.sty` | Page layout. Package options: `submission` (anonymous, line numbers), `acceptedWithA`, `copyedit` |
| `acl_natbib.bst` | Author–year bibliography style (natbib) |
| `tacl2021v1-template.tex` | The official example paper, with the formatting rules in its text |
| `tacl2021.bib` | Bibliography for the example paper |

## Build

```bash
pdflatex paper && bibtex paper && pdflatex paper && pdflatex paper
```

## Submission rules worth remembering

- A long paper has at most **10 pages** of content. References and appendices do not count.
- Appendices are limited to replication details (up to 5 pages) and complementary results (up to 3 pages). Reviewers
  are not required to read them.
- Reviewing is anonymous. Do not put author names, acknowledgements, or links to your own repository in the
  submission.
