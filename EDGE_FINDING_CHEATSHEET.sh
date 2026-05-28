#!/bin/bash
# EDGE FINDING CHEAT SHEET
# Copy and paste any of these commands

# Project directory
cd "/Users/gabriel.affonso/Documents/BOT/BOT ADA 01"

# ============================================================================
# QUICK START: Run everything at once
# ============================================================================

# This is all you need to do:
python3 25_orchestrate_edge_finding.py

# Then read: reports/EDGE_FINDING_EXECUTIVE_REPORT.txt


# ============================================================================
# Individual scripts (for exploration or debugging)
# ============================================================================

# Rigorous validation (strict out-of-sample test)
python3 21_find_edge_rigorous_multitimeframe.py

# Creative search (try alternatives like Sharpe threshold, ensemble, etc)
python3 22_creative_edge_search.py

# Cross-timeframe ensemble (combine 1m/5m/15m predictions)
python3 23_cross_timeframe_ensemble.py

# Statistical patterns (mean reversion, momentum, simple rules)
python3 24_statistical_edge_finder.py

# Orchestrate all 4 scripts + generate report
python3 25_orchestrate_edge_finding.py


# ============================================================================
# After running, check these files
# ============================================================================

# Main output: Executive report (read this first!)
open reports/EDGE_FINDING_EXECUTIVE_REPORT.txt

# Master table of all candidates
open reports/CONSOLIDATED_EDGE_CANDIDATES.csv

# Individual results from each method
open reports/edge_search_rigorous_results.csv
open reports/creative_edge_search_results.csv
open reports/cross_timeframe_ensemble_results.csv
open reports/statistical_edge_findings.csv


# ============================================================================
# Typical workflow
# ============================================================================

# 1. Run everything
python3 25_orchestrate_edge_finding.py

# 2. Check executive report
cat reports/EDGE_FINDING_EXECUTIVE_REPORT.txt

# 3a. If candidates found with PASS:
#     → Validate in fresh data
#     → Create forward test script

# 3b. If candidates found with consensus (2+ methods):
#     → Run script 21 manually to validate those specific candidates
#     → Focus on top 3-5 by consensus

# 3c. If nothing found:
#     → Accept that current setup has no edge
#     → Try different features/pairs/timeframes
#     → Or use script 24 findings (statistical patterns) as new research direction


# ============================================================================
# Analysis tips
# ============================================================================

# See top candidates from rigorous validation:
grep "PASS\|WATCH" reports/edge_search_rigorous_results.csv

# See candidates that passed multiple methods:
# (search for num_methods_passed >= 2 in CONSOLIDATED_EDGE_CANDIDATES.csv)

# See which pairs/timeframes were tested:
wc -l reports/consolidated_edge_candidates.csv

# Compare OOS vs in-sample (if high gap = overfitting):
cut -d',' -f1,4,8 reports/edge_search_rigorous_results.csv | head -20


# ============================================================================
# If you want to modify parameters
# ============================================================================

# Edit harsh criteria in script 21:
# nano 21_find_edge_rigorous_multitimeframe.py
# Look for: HARSH_CRITERIA = { ... }

# Edit which pairs to test:
# nano 25_orchestrate_edge_finding.py
# Look for: pairs = ["ADAUSDC", "XRPUSDC", ...]

# Edit number of folds (fewer = faster):
# Search for: n_folds = 22
# Change to: n_folds = 10


# ============================================================================
# Troubleshooting
# ============================================================================

# If scripts fail, check Python version:
python3 --version

# Make sure dependencies are installed:
pip install xgboost scikit-learn pandas numpy scipy joblib

# If specific dataset missing, check what exists:
ls -la data/labels/ | grep labeled

# If feature columns missing:
ls -la data/labels/ | grep model_columns
