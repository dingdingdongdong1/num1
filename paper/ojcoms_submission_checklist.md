# OJ-COMS Submission Checklist

Checked date: 2026-07-06

Official source:
https://www.comsoc.org/publications/journals/ieee-ojcoms/policies-guidelines

## Manuscript Package

- [ ] Submit manuscript text as PDF through the OJ-COMS submission site.
- [x] Keep the manuscript in the IEEE Open Journal LaTeX template.
- [x] Current PDF is 25 pages or fewer, so classify as an Original Manuscript.
- [ ] Confirm all author names, affiliations, corresponding author, and funding note.
- [ ] Confirm ORCID is available for every author.

## Figures and Graphical Abstract

- [ ] Upload every manuscript figure as an individual file.
- [ ] Accepted figure formats include PS, EPS, PDF, PNG, or TIF.
- [x] Prepare a graphical abstract for peer review at initial submission.
- [ ] Re-upload the graphical abstract with final files after acceptance.
- [x] Generated graphical abstract: `paper/figures/graphical_abstract.png`.
- [x] Generated vector companion: `paper/figures/graphical_abstract.pdf`.
- [x] Graphical abstract message: raw graph policy -> shield repair -> repair-attribution metrics -> local-search comparison.

## Companion Artifacts

- [x] Include `paper/revision_artifacts/artifact_manifest.md` as the artifact map.
- [x] Include seed-level CSVs and paired-test outputs from `paper/revision_artifacts/`.
- [x] Include regeneration commands listed in the manifest.
- [x] Include reward-weight sensitivity CSV/TEX/figure artifacts.
- [x] Include BC-regularization sensitivity CSV/TEX/figure artifacts.
- [x] Include repair-aware imitation CSV/TEX/figure artifacts and repair-label diagnostics.
- [x] Include observation-stress CSV/TEX/figure artifacts.
- [x] Include shield/local-search alignment CSV/TEX artifacts.
- [x] State that only synthetic simulation data are used.
- [x] Prepare `paper/cover_letter_draft.md`.
- [x] Prepare `paper/reviewer_quickstart.md`.

## Policy and Cost

- [ ] Confirm the article is original and not under consideration elsewhere.
- [ ] If based on a conference paper, disclose it in the submission system and manuscript, and include a difference summary when required.
- [ ] Confirm open-access funding route. OJ-COMS lists the 2026 APC as US$2160.
- [ ] Check whether IEEE or IEEE Society membership discounts apply.

## Final Pre-Upload Checks

- [ ] Rebuild LaTeX from a clean auxiliary state.
- [x] Confirm no undefined citations or references.
- [x] Confirm no major overfull boxes affecting visible layout.
- [x] Confirm title, abstract, contribution list, local-search positioning, limitations, and conclusion all use diagnostic-framework framing.
- [x] Confirm no claim of O-RAN deployment readiness, latency advantage, universal dominance, or broad 6G generalization.
