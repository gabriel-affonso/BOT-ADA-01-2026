# Edge Finding Scripts - Quick Reference

## What Was Created

5 Python scripts to find trading edge through rigorous and creative methods:

| Script | Purpose | Run Time |
|--------|---------|----------|
| **21_find_edge_rigorous_multitimeframe.py** | Strict out-of-sample validation with harsh criteria | 2-5m |
| **22_creative_edge_search.py** | Hyperparameter sweep, alternative threshold selection, ensemble | 3-8m |
| **23_cross_timeframe_ensemble.py** | Combine predictions across 1m/5m/15m timeframes | 5-10m |
| **24_statistical_edge_finder.py** | Simple statistical patterns (mean reversion, momentum, etc) | 2-4m |
| **25_orchestrate_edge_finding.py** | Run all 4 scripts + generate consolidated report | 15-30m |

## How to Use

### The Quick Way (Recommended)

```bash
cd "/Users/gabriel.affonso/Documents/BOT/BOT ADA 01"
python3 25_orchestrate_edge_finding.py
```

This will:
1. Run all 4 edge-finding methods
2. Consolidate results showing which methods passed each candidate
3. Generate `EDGE_FINDING_EXECUTIVE_REPORT.txt` with clear next steps

### The Detailed Way (For Exploration)

Run individual scripts to explore specific angles:

```bash
python3 21_find_edge_rigorous_multitimeframe.py  # Strict validation
python3 22_creative_edge_search.py               # Try alternatives
python3 23_cross_timeframe_ensemble.py           # Multi-timeframe edge
python3 24_statistical_edge_finder.py            # Simple patterns
```

## Key Output Files

After running script 25:

- `reports/CONSOLIDATED_EDGE_CANDIDATES.csv` — Master table with all candidates and which methods passed them
- `reports/EDGE_FINDING_EXECUTIVE_REPORT.txt` — Human-readable report with recommendations
- `reports/edge_search_rigorous_results.csv` — Results from script 21
- `reports/creative_edge_search_results.csv` — Results from script 22
- `reports/cross_timeframe_ensemble_results.csv` — Results from script 23
- `reports/statistical_edge_findings.csv` — Results from script 24

## How to Interpret Results

### From Script 21 (Rigorous)
- `recommendation = PASS` → Edge passed harsh criteria, ready for next validation
- `recommendation = WATCH` → Close but not quite, investigate further
- `recommendation = REJECT` → Failed validation criteria

### From Script 22 (Creative)
- `expectancy > 0.0002` → Potential, especially if using ensemble
- `expectancy < 0.0001` → Too weak to trade

### From Script 23 (Ensemble)
- `recommendation = PASS` + `consensus_strength > 0.7` → Strong consensus, very robust
- `recommendation = WATCH` → Worth investigating

### From Script 24 (Statistical)
- `mean_reversion_pval < 0.05` → Statistically significant mean reversion detected
- `best_simple_exp > 0.0001` → Simple threshold strategy found something
- Multiple significant findings → Good robustness indicator

### From Script 25 (Consolidated)
- `num_methods_passed >= 3` → Consensus winner (passed 3+ different methods)
- `num_methods_passed >= 2` → Interesting (multiple confirmations)
- `num_methods_passed = 1` → Speculative (single method only)

## What to Do With Results

### Best Case: PASS in Script 21
```
→ Edge found and validated out-of-sample
→ Next: Test on fresh data (forward test)
→ Then: Ready for live trading if forward test holds
```

### Good Case: Multiple Methods Agree (Consensus >= 2)
```
→ Different approaches found similar edge
→ Less likely to be overfitted
→ Next: Run script 21 rigorously on top consenssus candidates
```

### Bad Case: No Method Finds Edge
```
→ Current setup has no tradeable edge
→ Consider: Different features, different pairs, different timeframes
→ Or accept: This market/period simply has no edge
```

## Detailed Guide

See `EDGE_FINDING_GUIDE.md` for:
- Detailed explanation of each script
- Parameter descriptions
- Interpretation guidelines
- Troubleshooting
- What to do with each type of result

## Philosophy

These scripts implement the principle: **Hold the line on out-of-sample validation.**

- If an edge doesn't beat costs in holdout, it's dead
- If only one method finds it, be skeptical
- If multiple methods find it, confidence increases
- Simplicity often beats complexity (see script 24)

## Parameters to Adjust

If you want to modify validation criteria, edit these in each script:

**Script 21 (Rigorous):**
```python
HARSH_CRITERIA = {
    "min_net_expectancy": 0.0001,  # Minimum to beat costs
    "min_profit_factor": 1.05,     # Minimum PF
    "min_win_rate": 0.50,          # Minimum WR
    # ... etc
}
```

**Script 24 (Statistical):**
- Adjust statistical test thresholds (p-values)
- Change feature subset selection

## Troubleshooting

**Scripts run too slowly:**
- Reduce n_folds in scripts (e.g., 22 → 10)
- Limit datasets tested by editing glob patterns

**Get "Model columns not found" error:**
- Make sure `data/labels/[pair]_[timeframe]_model_columns.txt` exists
- If missing, run `02_build_features.py` or `03_build_labels.py`

**All results very negative:**
- This might be correct! Most setups don't have edge
- If all 4 methods agree it's negative, accept it and move on
- Try different pairs, features, or timeframes

## Next Steps After Finding Edge

1. **If PASS found:** Create forward test script to validate on fresh data
2. **If consensus found:** Run rigorous validation on top candidates
3. **If nothing found:** Explore different feature engineering or pairs
