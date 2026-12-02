# Project Bujji — Autoresearch Loop (`program.md`)

## Rules of the Autonomous Experiment Loop
1. **Single Editable Asset:** You may modify ONLY `bujji/train/bujji_train_config.py`. Never touch eval scripts, held-out datasets, `budget_guard.py`, or `aa_decision_index_v21.py`.
2. **Fixed Wall-Clock Cap:**
   - Stage-1 SFT sweeps on HF `RTX 6000 PRO` (`--timeout 8h` wrapper): **12 minutes (`720s`)** max per run.
   - Stage-2 GRPO sweeps on Modal `B200`: **15 minutes (`900s`)** max per run.
3. **Hard Budget Circuit-Breakers:**
   - `MAX_AUTORESEARCH_USD = $45.00`
   - `MAX_GLOBAL_GPU_USD = $425.00` (inside `$475.00` total solo GPU credit)
   - `MAX_CONSECUTIVE_REVERTS = 5`
4. **Ratchet Acceptance Criteria (ALL must pass to `KEEP`):**
   - `general_cap_drop_pct <= 1.5%` (White Circle Gate #4)
   - `flip_rate <= 2.5%` (`AA-Symmetry`)
   - `ratchet_score >= best_ratchet_score + 0.15`
5. **Commit or Revert:**
   - PASS -> `git commit` `bujji/train/bujji_train_config.py` + `runs/results.tsv`.
   - FAIL -> `git checkout -- bujji/train/bujji_train_config.py` (append FAIL row to `runs/results.tsv`).
