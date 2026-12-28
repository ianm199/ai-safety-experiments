# AI safety experiments

Small, open experiments. Each section asks one question and keeps its code, results and failed predictions together.

| Section | Question | So far |
|---|---|---|
| [**compute-verification**](compute-verification) | Can an inspector who does not trust an AI operator check what the operator's chips did? | Software can check that a logged reply is right, audit KV prefix caches, and screen for hollowed weights. It cannot yet show that nothing else ran. |
| [**probe-drift**](probe-drift) | Does serving an open model in 4-bit break frozen linear safety probes, and what fixes the operating point? | FP8 and INT8 leave probes intact; 4-bit breaks operating points across 1.5B–8B models even at 0.99–1.00 AUROC. Paired unlabeled standardization (0 labels) and mixed BF16+4-bit QAT probes fix it. |

The [website](https://ianm199.github.io/ai-safety-experiments/) links to the write-ups and a proof you can check in your browser.

## How the repository is laid out

- **Each section stands alone.** It has its own README, claims, ledger and write-ups, and you can read it without the rest.
- **Shared code comes last.** Something moves to the top level once two sections need it.
- **Tests run per section.** Each section has its own workflow in [`.github/workflows`](.github/workflows).

| Folder | What it holds |
|---|---|
| [`site`](site) | The website's front page |
| [`tools`](tools) | `build_site.mjs` builds every public page. `deploy_site.sh` commits the result to the local `gh-pages` branch. |

AI agents did much of the work, including most of the code and text. Each section says how far to trust its results.

MIT License, see [`LICENSE`](LICENSE).
