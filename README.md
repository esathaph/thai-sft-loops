# Loops in cheap Thai fine-tuning

Code, frozen pre-registrations and results for the paper
**"KL-to-Base Prevents and Rank-1 Edits Reduce Loops in Cheap Thai Fine-Tuning"** (Eakkachat Sathaphon, KMITL, 2026).
Paper: [`paper/main.pdf`](paper/main.pdf) (23 pages). arXiv link: *to be added.*

## In one paragraph

LoRA fine-tuning is the default cheap way to teach a small open model a new language. Fine-tuning Qwen3.5-0.8B on
Thai (WangchanThaiInstruct) improved Thai knowledge (Belebele-th **0.417 to 0.568**), but the model started repeating
itself: greedy generations looped on **121 to 183 of 200** held-out prompts, against **13** for the base model.
After ruling out template, EOS and truncation bugs, a token-level **KL penalty to the frozen base model** brought
loops back within a pre-registered gate (+2 loops per 200, replicated on a second seed) while keeping **78 to 79%**
of the fine-tuning gain. The paper also tests rank-one weight edits and activation steering as cheaper fixes, and
reports what did not work.

| | |
|---|---|
| **Question** | Why does cheap Thai LoRA fine-tuning make a small model loop, and what is the cheapest fix that keeps the gain? |
| **Main result** | KL-to-base fixes penalised-decoding loops (+2 [0, 5] per 200 prompts; second seed +1 [-2, 5]) and beats the unanchored recipe by 19 [10, 28] loops over 400 prompts |
| **Also tested** | A cleaner recipe and a self-distillation mix (both missed the gate); rank-one edits (remove 0.34 to 0.85 of the loop excess); activation steering (removes 0.56, keeps 95% of the gain) |
| **Limits** | One model, one dataset; greedy decoding still loops (84 to 87 of 200); no human rating of Thai outputs |
| **Method** | Every decisive test was pre-registered before it ran: claims, arms, seeds, fresh prompts, thresholds and allowed wording are frozen in `prereg/` |
| **Stack** | Python, PyTorch, Hugging Face Transformers, PEFT (LoRA) |

## Repository

| Path | Contents |
|---|---|
| `paper/` | Paper source (`main.tex`, `main.bbl`), figures, `make_figures.py`, built `main.pdf` |
| `prereg/` | Frozen pre-registrations: `prereg*.json` (read by the code) and the matching `PREREG_*.md` text |
| `code/` | Training, evaluation, locking and verdict scripts for each study, with their CPU unit tests (`test_*.py`) |
| `results/` | The scored outcome of each study (`verdict*.json`, `score.json`, power analyses) that the paper's numbers come from |

Studies, in order: **D1** (fine-tuning envelope), **D1b** (repetition penalty), **D3** (recipe fix vs self-distillation),
**D3b** (KL-to-base), **D3c** (second-seed replication), **R1** (rank-one edits), **S3** (activation shift and steering).

## Reproducing

- The code is kept **byte-for-byte as it ran**, because each pre-registration records the SHA-256 of the code it
  froze. Comments and defaults therefore still show the original machine's paths (`/home/user/...`); change them
  locally to run.
- Needs a CUDA GPU, the `Qwen/Qwen3.5-0.8B` base model, the `airesearch/WangchanThaiInstruct` dataset and the
  evaluation sets loaded in `code/ft_lib.py` (Belebele, MMLU, XNLI, XCOPA, MATH-500, alpaca-cleaned) from the Hugging Face Hub, plus `torch`, `transformers`, `peft` (0.21.2 was used), `numpy`, `pandas` and `scipy`.
- Unit tests run on CPU, for example `cd code && python -m unittest test_d3b`.
- Model generations and adapters are not included (about 390 MB). The verdict files hold every number the paper
  reports.

## Use of AI tools

LLM agents assisted with code, experiment orchestration, literature screening and drafting. The research question,
the go/stop decisions and every claim are the author's responsibility. See the Limitations section of the paper.

## License

Code: Apache-2.0 ([LICENSE](LICENSE)). Paper text and figures: CC BY 4.0.
