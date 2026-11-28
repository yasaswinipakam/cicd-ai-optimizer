"""Build notebooks/viva_code_walkthrough.ipynb, the code walkthrough for the viva.

    python notebooks/build_viva_notebook.py          # write the notebook
    jupyter nbconvert --execute --inplace notebooks/viva_code_walkthrough.ipynb   # (optional) refresh outputs

Every code cell shows real source pulled from the project with inspect, so the
notebook never goes out of date when the code changes.
"""
from pathlib import Path

import nbformat as nbf

cells = []
md = lambda text: cells.append(nbf.v4.new_markdown_cell(text.strip()))
code = lambda text: cells.append(nbf.v4.new_code_cell(text.strip()))

md("""
# AI-Driven CI/CD Build Failure Prediction: code walkthrough

This notebook walks through the project's key code. Every code block is **pulled live from the source files** (with its file and line number), so what you see is exactly what runs. Small demos show each part working.

**Route:** leakage prevention → a webhook arrives → its history is built → the model → scoring one build → the alert decision → API and dashboard → tests.

Run it top to bottom: *Kernel → Restart & Run All*.
""")

md("## 0. Setup")
code('''
# Make the project importable and define show(), which displays a function's real source code.
import inspect, os, sys, json, hmac, hashlib, subprocess, warnings
warnings.filterwarnings("ignore")   # hide library deprecation notices so the output stays readable
from pathlib import Path
import numpy as np
import pandas as pd
from IPython.display import Code, Markdown, display

ROOT = Path.cwd()
while not (ROOT / "src").exists():          # works from notebooks/ or from the project root
    ROOT = ROOT.parent
os.chdir(ROOT)
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

def show(obj, start=None, end=None):
    """Show the real source of a function/class, or lines start..end of a file, with file and line."""
    if isinstance(obj, str):                                   # a file path
        lines = (ROOT / obj).read_text().splitlines()
        first, last = start or 1, end or len(lines)
        src, path = "\\n".join(lines[first - 1:last]), obj
    else:                                                      # a Python object
        src_lines, first = inspect.getsourcelines(obj)
        src, path = "".join(src_lines), Path(inspect.getsourcefile(obj)).relative_to(ROOT)
    display(Markdown(f"**`{path}`**, line {first}"))
    display(Code(src, language="javascript" if str(path).endswith(".js") else "python"))

print("Project folder:", ROOT.name)
''')

# ---------------------------------------------------------------- leakage
md("""
## 1. Data leakage prevention

**Leakage** = training or predicting with information that would not exist when the build is triggered. It is why published results often look far better than real use (on our data: AUC 0.91 with a random split vs 0.63 under an honest protocol).

The project prevents it with six safeguards:

| # | Safeguard | Where |
|---|---|---|
| 1.1 | Availability registry: post-build fields are blocked | `src/features/availability_guard.py` |
| 1.2 | Finish-time-safe history (live) | `src/features/stream_context.py` |
| 1.3 | Finish-time-safe history (training) | `src/models/phase1_rigor_evaluation.py` |
| 1.4 | Brute-force check of the history in every run | `_assert_stream_history` |
| 1.5 | Chronological folds, never random splits | `scripts/evaluate_gha_tier_e.py` |
| 1.6 | Model standardised with training statistics only | `src/models/tier_e.py` |

Plus a test proving live history equals training history (1.7).
""")

md("""
### 1.1 Availability registry

Every column is recorded with the stage at which it becomes known. The predictor refuses to start if any input is not available before the build runs.
""")
code('''
from src.features.availability_guard import (FeatureAvailabilityError, assert_features_available_for_prediction,
                                             load_feature_availability_registry)
show(assert_features_available_for_prediction)
''')
code('''
# What the registry says about a few fields:
registry = load_feature_availability_registry()
for name in ["git_diff_src_churn", "hist_stream_prev_failed", "tr_duration", "tr_log_num_tests_failed", "gh_num_pr_comments"]:
    r = registry[name]
    print(f"{name:26s} stage={r['availability_stage']:13s} usable before the build? {r['available_at_prediction_time']}")

# Try to predict with a post-build (leaky) field: the guard refuses.
try:
    assert_features_available_for_prediction(["git_diff_src_churn", "tr_log_num_tests_failed"])
except FeatureAvailabilityError as error:
    print("\\nBLOCKED ->", error)
''')

md("""
### 1.2 Finish-time-safe history (live service)

A previous build's outcome counts **only if it finished strictly before** the new build started. A build that is still running counts as *in flight*: we use the fact that it exists, never its result.
""")
code('''
from src.features.stream_context import PriorBuild, stream_context
show(stream_context)
''')
code('''
# Demo: build 1 finished before "now"; build 2 started earlier but finishes AFTER now.
now = pd.Timestamp("2026-09-20 12:00", tz="UTC")
prior = [
    PriorBuild(1, now - pd.Timedelta(hours=3), "brmain", finished_at=now - pd.Timedelta(hours=2), failed=True),
    PriorBuild(2, now - pd.Timedelta(minutes=30), "brmain", finished_at=now + pd.Timedelta(minutes=10), failed=False),
]
ctx = stream_context(prior, started_at=now, stream="brmain", previous_build_id=2)
for key in ["hist_stream_completed", "hist_stream_prev_failed", "ctx_repo_pending", "ctx_prevbuild_pending", "hist_prevbuild_failed"]:
    print(f"{key:24s} = {ctx[key]}")
print("\\nOnly build 1 is history. Build 2's outcome ('passed') is NOT used: it is counted as still running.")
''')

md("""
### 1.3 The same rule in training

The training pass walks each repository's builds in start order with a **heap** (priority queue) of running builds, ordered by finish time. Before scoring a build it pops only builds that had already finished.
""")
code('''
from src.models.phase1_rigor_evaluation import add_safe_history
show(add_safe_history)
''')

md("""
### 1.4 Brute-force verification in every run

The fast heap code is re-checked against a slow, obvious recomputation on sampled repositories. A deliberately leaked feature makes this fail.
""")
code('''
from src.models.phase1_rigor_evaluation import _assert_stream_history
show(_assert_stream_history)
''')

md("""
### 1.5 Chronological folds (walk-forward)

Builds are sorted by time; fold *k* is tested after training only on folds 1..k−1. Fold boundaries are moved past tied timestamps so no two runs from the same second end up on both sides.
""")
code('''
from evaluate_gha_tier_e import chronological_folds
show(chronological_folds)
''')
code('''
# Demo: 9 runs, the 3rd and 4th created in the same second.
times = pd.Series(pd.to_datetime(["2026-09-01 10:00:00", "2026-09-01 10:00:05", "2026-09-01 10:00:09", "2026-09-01 10:00:09",
                                  "2026-09-01 10:00:20", "2026-09-01 10:00:30", "2026-09-01 10:00:40", "2026-09-01 10:00:50",
                                  "2026-09-01 10:01:00"], utc=True))
for k, fold in enumerate(chronological_folds(times, k=3), 1):
    print(f"fold {k}: rows {[int(i) for i in fold]}  times {[t.strftime('%H:%M:%S') for t in times.iloc[fold]]}")
print("\\nThe two 10:00:09 runs stay together, so training never contains a run from the same instant as a test run.")
''')

md("""
### 1.6 Standardise with training statistics only

The blend rescales each model's scores with the mean and standard deviation of the **training** scores, saved at `fit` time. Using test-set statistics would leak information about the test set.
""")
code('''
from src.models.tier_e import TierEBlend
show(TierEBlend._blend)
show(TierEBlend.fit)
''')

md("""
### 1.7 Proof: live history equals training history

This test replays the same synthetic GitHub Actions history through the offline training pass and the live function, and checks every value, row by row.
""")
code('''
from tests import test_tier_e_gha
show(test_tier_e_gha.test_live_gha_context_matches_the_training_pass)
''')
code('''
# Run the leakage-related tests right now.
result = subprocess.run([sys.executable, "-m", "pytest", "-q", "--color=no", "-p", "no:warnings",
                         "tests/test_stream_context.py", "tests/test_tier_e_gha.py", "tests/test_availability_guard.py"],
                        capture_output=True, text=True, cwd=ROOT)
print(result.stdout[-600:])
''')

# ---------------------------------------------------------------- webhook
md("""
## 2. A webhook arrives

GitHub calls the API when a workflow run is **requested** (before it runs) and when it **completes**. The request is first authenticated with an HMAC-SHA256 signature.
""")
code('''
from api.routers import webhooks
show(webhooks.verify_github_signature)
''')
code('''
# Demo: a correctly signed body is accepted, a tampered body is rejected.
secret = "demo-secret"
body = b'{"action": "requested", "workflow_run": {"id": 1}}'
signature = "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
print("genuine request :", webhooks.verify_github_signature(body, signature, secret))
print("tampered request:", webhooks.verify_github_signature(body.replace(b"1", b"2"), signature, secret))
''')
code('''
show(webhooks.github_actions_webhook)        # routes requested -> score, completed -> record outcome
show(webhooks._score_github_workflow_run)    # builds the inputs and scores the run
''')

# ---------------------------------------------------------------- stream
md("""
## 3. Building the run's history

A **stream** is the run's pull request (author + head branch) or, for push runs, its branch. The API rebuilds the stream's history from the repository's stored runs before every prediction.
""")
code('''
from src.features.stream_context import gha_stream_key
show(gha_stream_key)
print(gha_stream_key("pull_request", "alice", "fix-login"), "|", gha_stream_key("push", "alice", "main"))
''')
code('''
from api.routers import pipelines
show(pipelines._with_stream_context)
''')

# ---------------------------------------------------------------- model
md("""
## 4. The model: Tier E blend

Two LightGBM models on the same features: a **binary classifier** and a **ranker** (XE-NDCG objective, one query = one repository's builds in one month). Their scores are standardised with training statistics, averaged 50/50, and mapped to a probability with Platt scaling.
""")
code('''
from src.models.phase1_rigor_evaluation import _lgbm_params, _rank_groups
show(_lgbm_params)      # fixed before any confirmation data was scored
show(_rank_groups)      # repository x month ranking queries
''')
code('''
show(TierEBlend)
''')

# ---------------------------------------------------------------- predictor
md("""
## 5. Scoring one build with the deployed model

`CICDPredictor` loads the deployed model and turns a live payload into exactly the columns the model was trained on.
""")
code('''
from src.inference.predictor import CICDPredictor
show(CICDPredictor._gha_derived)
''')
code('''
# Load the real deployed model and score two hypothetical runs that differ only in their history.
predictor = CICDPredictor()
print("Model:", predictor.best_model_name, "| inputs:", predictor.input_schema)

def history(previous_failed: bool) -> dict:
    """A typical established branch: 10 finished runs at a 20% failure rate, nothing running."""
    last = int(previous_failed)
    return {"hist_prev_failed": last, "hist_stream_prev_failed": last, "hist_prevbuild_failed": last, "hist_stream_streak": last,
            "hist_repo_fail_rate_5": 0.2, "hist_repo_fail_rate_all": 0.2, "hist_repo_ewma": 0.2,
            "hist_stream_fail_rate_5": 0.2, "hist_stream_fail_rate_all": 0.2, "hist_stream_completed": 10,
            "ctx_prevbuild_pending": 0, "ctx_stream_pending": 0, "ctx_repo_pending": 0, "ctx_repo_started_1h": 1,
            "ctx_hours_since_stream_start": 24}

change = {"event": "pull_request", "head_branch": "feature", "additions": 40, "deletions": 10, "files_modified": 3, "num_parents": 1}
for label, prev_failed in [("previous run passed", False), ("previous run FAILED", True)]:
    result = predictor.full_analysis({**change, **history(prev_failed)}, include_explanation=True)
    print(f"\\n{label}: failure risk {result['prediction']['failure_probability']:.1%}")
    for item in result["explanation"][:4]:
        arrow = "raises" if item["shap_value"] > 0 else "lowers"
        print(f"   {item['feature']:30s} = {item['value']:<6g} {arrow} risk ({item['shap_value']:+.2f})")
''')

# ---------------------------------------------------------------- alerts
md("""
## 6. The alert decision: per-repository review budget

A run is an **alert** when its risk reaches the 85th percentile of its own repository's last 100 scores, so each repository reviews its riskiest 15%. Until a repository has 20 scored runs, a typical-repository threshold (0.893) is used.
""")
code('''
from src.inference import alert_policy
show(alert_policy.repository_threshold)
''')
code('''
rng = np.random.default_rng(0)
quiet_repo = list(rng.uniform(0.00, 0.20, 60))     # a repository whose builds all look low-risk
noisy_repo = list(rng.uniform(0.40, 0.95, 60))     # a repository whose builds all look risky
for label, scores in [("new repository (5 scores)", quiet_repo[:5]), ("quiet repository", quiet_repo), ("noisy repository", noisy_repo)]:
    threshold, basis = alert_policy.repository_threshold(scores, fallback=0.893)
    print(f"{label:26s} alert threshold {threshold:.3f}  ({basis})")
print("\\nEach repository gets its own bar, so both review their riskiest 15% instead of one flooding and one never alerting.")
''')

# ---------------------------------------------------------------- deployed = tested
md("""
## 7. The deployed model is exactly the tested model

Training the deployed model fails unless it reproduces the research evaluation's predictions on the held-out fold.
""")
code('''
show("src/models/train_tier_e_gha.py", 84, 94)
meta = predictor.model.metadata
print("max difference from research predictions:", meta["reproduces_research_fold10_max_abs_diff"])
print("holdout within-repo AUC:", round(meta["holdout_metrics"]["macro_within_repo_auc"], 3),
      "| unseen repository:", round(meta["new_repository_holdout_metrics"]["macro_within_repo_auc"], 3))
''')

# ---------------------------------------------------------------- API + frontend
md("""
## 8. API endpoints and the frontend connection

**Submit Build** scores a run with the repository's stored history; **What-If** scores hypothetical inputs without touching the database. The React dashboard calls both through one axios client.
""")
code('''
show(pipelines.create_build)
''')
code('''
from api.routers import predict
show(predict.what_if_prediction)
show("dashboard/src/api/client.js")
''')

# ---------------------------------------------------------------- tests
md("## 9. The full test suite")
code('''
result = subprocess.run([sys.executable, "-m", "pytest", "-q", "--color=no", "-p", "no:warnings"], capture_output=True, text=True, cwd=ROOT)
print(result.stdout.strip().splitlines()[-1])
''')

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = Path(__file__).resolve().parent / "viva_code_walkthrough.ipynb"
nbf.write(nb, out)
print("wrote", out)
