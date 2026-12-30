# AI safety experiments

Small, open experiments. Each section asks one question and keeps its code, results and failed predictions together.

| Section | Question | So far |
|---|---|---|
| [**compute-verification**](compute-verification) | Can an inspector who does not trust an AI operator check what the operator's chips did? | Software can check that a logged reply is right, audit KV prefix caches, and screen for hollowed weights. It cannot yet show that nothing else ran. |
| [**probe-drift**](probe-drift) | When does compressing a model or its KV cache break internal safety tools, and how do you catch it? | Across 6 open models (`Qwen2.5`, `Llama-3`, `Gemma-2`), 8-bit weights and centered 8-bit KV caches keep probes, sparse autoencoders, and steering intact. 4-bit weights break all three (and linear maps cannot repair SAE feature churn), excluding Token 0 (BOS) fixes 4-bit KV centering on both Qwen and Llama, and an 80-prompt unlabeled residual check flags failures before launch (`0.919` AUROC). |
| [**monitorshift**](monitorshift) | Can white-box safety tools survive production serving compression with zero labeled data from the compressed server? | Installable 5-track benchmark (`T1` probes, `T2` public SAEs, `T3` behavioral steering, `T4` 0-label pre-deployment gates, `T5` cross-architecture 4-bit KV quantizers) with SHA-256 locked checkers, explicit unlabeled budgets, cluster-bootstrap 95% CIs, and a reproducible CPU CLI. |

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
