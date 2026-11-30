# Class 3: Retrieval-depth and abstention learner

Continuation of Class 2's FastAPI documentation Q&A. Existing default /ask,
retrievers, pretrained generators and citation safeguards are retained.

Actions: 1, 3, 5 passages supplied to generation or 0 (abstain).
A shared top-five ranking is calculated once for features and fair prefix
comparison. This does not save retrieval search work; the cost being optimized
is generation evidence depth. Features: intercept, scaled question length,
top retrieval score, top-two score gap, and available passages. No gold labels.

Disjoint LinUCB stores A and b separately per arm, with ridge identity prior.
During training it chooses mean + alpha * confidence and updates only the chosen
arm. Deployment and held-out testing use the estimated mean with no updates.
Alpha = 0.5, five seeds 0–4, 20 shuffled development epochs. Repeated epochs
reuse the same observed rewards, not independent measurements.

Reward: +1 for proxy-correct answer, -2 for incorrect answer, 0 for abstention,
less lambda * token units (lambda = 0.0001). Correctness requires all labelled
keyword groups, relevant citations and supported sentences. This is a conservative
automatic proxy, not semantic ground truth. For extractive mode, the token count
is an estimated hypothetical prompt/output cost, not billed tokens. A pretrained
HF generator can be evaluated separately; its input tokenizer is counted and
output is re-tokenized. Timing is recorded separately.

The six additional questions are development-only. Original validation/test
labels are unchanged. The Class 2 test set is held out from RL training,
although it was previously used for Class 2 evaluation. Baselines: random,
k=1 (cheapest retrieval arm), best fixed dev arm including abstain, and explicit
always-abstain (cheapest overall action). Evaluate all on the same requests.
Report mean and sample SD across seeds, coverage, proxy accuracy, token units,
false/correct abstention, action counts, and learning curves.

Reward hacking: abstaining on all requests scores zero while providing no useful
answers. Compare false abstention on answerable requests, correct abstention,
and coverage; do not tune on test to force a positive result. Review 20
predictions in manual-review.csv against the source evidence and record one
specific failure for the video. Keyword stuffing can also fool proxy correctness.

## Reproduce on Windows without Docker or API keys

From the repository root in PowerShell:

```powershell
python -m venv .venv-rl
.\.venv-rl\Scripts\python.exe -m pip install -r requirements-rl.txt
.\.venv-rl\Scripts\python.exe -m pip install -e . --no-deps
$env:HF_HUB_OFFLINE="1"
$env:TRANSFORMERS_OFFLINE="1"
.\.venv-rl\Scripts\python.exe -m pytest -m "not slow"
.\.venv-rl\Scripts\python.exe -m docqa check-questions
.\.venv-rl\Scripts\python.exe -m docqa.rl_evaluate
$env:DOCQA_CONFIG="configs/rl-offline.json"
.\.venv-rl\Scripts\python.exe -m uvicorn server.app:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000. Select adaptive mode to use seed 0's frozen policy.
Load evaluation results to view the held-out comparison. Existing /ask stays
available. The full offline experiment writes the reward table, checkpoints,
summary, seed results, decision logs, plots and manual-review template to
reports/rl. No results are claimed until those commands finish successfully.

For the full original Transformer environment follow the Class 2 README.
Do not mix a checkpoint generated from one configuration with another.

Shortcut for Windows (runs tests, validates the dataset, collects reports, then serves the demo):

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File ./scripts/verify-class3.ps1 -Serve
```

The execution-policy override is limited to this PowerShell process. Actual test and experiment output must be reviewed before submission. Team members should record their own real review, testing, corrections and interpretation; preserve the original commits and credit AI assistance according to course policy.
