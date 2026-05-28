# Edge Finding Philosophy & Design Principles

## The Core Problem

You have invested months in:
- Building pipelines to ingest market data
- Engineering features at multiple timeframes
- Creating labels for target outcomes
- Training walk-forward models
- But: **Nothing passes out-of-sample validation**

This is **normal and expected**.

Most trading setups have no edge. What separates winners from losers is:
1. **Accepting reality quickly** (not pretending weak edge is real)
2. **Systematic exploration** (not random parameter tweaking)
3. **Harsh validation** (not forgiving evaluation)

These scripts enforce all three.

---

## Design Philosophy

### Principle 1: Multiple Independent Validation Methods

Instead of relying on one approach (Script 21), test from 4 angles:

- **Rigor:** Out-of-sample walk-forward with harsh criteria
- **Creativity:** Alternative thresholds, hyperparameters, ensemble voting
- **Combination:** Multi-timeframe blending (maybe single TF is limiting)
- **Simplicity:** Statistical patterns (maybe we're overengineering)

**Why?** If only Script 21 finds edge, it might be the specific quirk of that method. 
If 2-4 scripts find edge, much more likely to be real.

### Principle 2: Consensus Over Perfection

Instead of hunting for single "best" strategy:
- Focus on candidates that **multiple methods agree on**
- A 0.0002% expectancy found by 3 methods > 0.001% found by 1 method

**Why?** Consensus indicates robustness. Single-method hits often overfit.

### Principle 3: Harsh Out-of-Sample Criteria

Criteria in Script 21 are BRUTAL:
- Expectancy > 0.0001 (must beat 0.01% + slippage + fees)
- PF > 1.05 (5% above breakeven)
- AUC > 0.52 (barely better than coin flip)
- 60%+ folds positive

**Why?** If it doesn't pass these, it's almost certainly luck, not edge.

### Principle 4: Simple > Complex

Script 24 tests simple statistical patterns.

Why include this when you have sophisticated ML in Script 21?

Because:
- Simple rules often don't overfit
- ML models often do (massively)
- If both find same edge, high confidence
- If only simple finds it, might be real edge hiding under ML noise

### Principle 5: Fail Fast, Fail Cheap

Each script designed to be:
- **Fast:** 2-30 min depending on scope
- **Non-destructive:** No state changes, read-only
- **Repeatable:** Can rerun with different params

**Why?** You should iterate. Run → See → Learn → Run again.

### Principle 6: Explicit Over Implicit

Every criterion, threshold, and decision is:
- **Named** (not magic numbers)
- **Documented** (why this value?)
- **Editable** (user can change)

Example:
```python
HARSH_CRITERIA = {
    "min_net_expectancy": 0.0001,  # Beat costs + slippage
    "min_profit_factor": 1.05,     # 5% above breakeven
    "min_folds_positive": 0.60,    # 60% of folds positive
}
```

Not hardcoded.

---

## What Each Script Represents

### Script 21: The Skeptic
*"Show me edge that survives out-of-sample validation with harsh criteria"*

Represents: Academic/institutional trader
- No nonsense
- Harsh but fair criteria
- Walk-forward validation
- Holds the line

### Script 22: The Creative
*"Maybe the edge is in different threshold logic or ensemble"*

Represents: Quant researcher
- Tests alternatives
- Doesn't assume first approach is right
- Ensemble often more robust than single model
- Willing to explore

### Script 23: The Multi-Scale Thinker
*"Maybe single timeframe is limiting. What if we combine 1m/5m/15m?"*

Represents: Professional trader
- Different scales have different information
- Consensus across scales = robustness
- Real edge often visible at multiple timeframes

### Script 24: The Pragmatist
*"Maybe we're overengineering. Simple rules often work better"*

Represents: Empiricist
- Occam's razor
- Looks for robust simple patterns
- Statistical testing vs black-box ML
- Sometimes you find gems in simplicity

### Script 25: The Orchestrator
*"Run all 4, show me consensus"*

Represents: Decision maker
- Don't know which method is right? Run all 4
- Consensus is more reliable than any single approach
- Make a decision quickly

---

## Common Scenarios & How to React

### Scenario A: Script 21 Finds PASS

```
You found: edge that passed harsh criteria out-of-sample
Confidence level: 65% (could still be luck)
Next step: Validate on fresh data (forward test)
Probability: 60% holds, 40% was luck

Recommendation: Test immediately on new data.
If holds: Go to Step 2 (money management, risk, position sizing)
If fails: Accept it was luck, move on
```

### Scenario B: No Script Finds Edge

```
You found: nothing
Confidence level: 90% (this is real, not measurement error)
Interpretation: Current setup has no tradeable edge
Next step: Change something

Options:
  1. Different features (maybe current ones suck)
  2. Different pairs (maybe ADA not tradeable)
  3. Different timeframes (maybe 1m too noisy)
  4. Different label config (maybe TP/SL wrong)
  5. Accept that this period/market has no edge
```

### Scenario C: Multiple Methods Find Edge, Different Values

```
Script 21: exp = 0.0001
Script 22: exp = 0.0003
Script 23: exp = 0.00015
Script 24: exp = 0.0002

Interpretation: All agree direction (positive), but value varies
Reason: Different methods measure differently
Next step: Run Script 21 on top consensus candidates
Confidence: 70% (strong multi-method agreement)
```

### Scenario D: Creative/Ensemble Find Edge But Rigorous Doesn't

```
Script 21: REJECT (exp = -0.00001)
Script 22: POTENTIAL (exp = 0.0002)
Script 23: PASS (exp = 0.00018)
Script 24: nothing

Interpretation: Possible overfitting in Scripts 22/23
Risk: Edge might not survive walk-forward
Next step: Investigate why Script 21 harsh criteria failed
Decision: Be skeptical, but don't ignore
```

---

## The Consensus Model

How to interpret `num_methods_passed`:

| Methods | Confidence | Action |
|---------|-----------|--------|
| 4 | 85% | Validate immediately |
| 3 | 70% | Validate with more folds |
| 2 | 50% | Investigate, run rigorous |
| 1 | 20% | Probably overfitted, skip |
| 0 | 5% | No edge, move on |

The confidence levels are **realistic**, not optimistic.

---

## When to Iterate vs When to Give Up

### Continue Searching (Keep the Project)
✓ Multi-method consensus found (2+)
✓ Rigorous validation showing PASS/WATCH
✓ Statistical patterns significant
✓ Edge hypothesis makes intuitive sense

### Pivot to Different Approach
✗ All 4 methods agree: nothing
✗ Months of work, still negative
✗ In-sample/out-of-sample gap huge (major overfitting)
✗ Only one method finds something (likely luck)

### Accept No Edge (Honest Conclusion)
✗ Tried 4 different methods, nothing found
✗ Searched multiple timeframes/pairs
✗ Criteria are reasonable (not too strict)
✗ This is the correct outcome many times

**HONESTY IS SUCCESS.** Knowing there's no edge is as valuable as finding edge.

---

## Design Decisions Explained

### Why So Many Datasets Are Tested

Each script tests many combinations:
- 5 pairs × 4 timeframes × 4 label configs = 80 combinations minimum

**Why?** If all fail, you know you searched comprehensively. Not just "I tested one thing."

### Why Walk-Forward Is 22 Folds

- Smaller folds = more realistic (live trading sees new data constantly)
- 22 folds ~= 1 month at 1 trade per 1000 candles
- Enough to see statistical variation
- Small enough to run in reasonable time

### Why Harsh Criteria

- Real edge needs to beat: commission (0.1%) + slippage (0.05%) = 0.15%
- On 0.80% TP / 0.50% SL, that's ~1.5% of potential profit
- If you can't beat that margin, you can't trade
- Better to know now than in live trading

### Why Multiple Methods

- No single method is perfect
- Different methods have different failure modes
- Consensus is stronger than individual opinion
- Makes you think differently about the problem

---

## The Honest Truth About Edge

1. **Most setups have no edge** - This is normal. Embrace it.

2. **Edge is often smaller than expected** - If you find 0.02% expectancy, celebrate.

3. **Out-of-sample is the only truth** - In-sample means nothing.

4. **Simple often beats complex** - Ensemble ML frequently loses to simple rule.

5. **Consensus beats conviction** - Trust what multiple methods agree on.

6. **Accepting "no edge" is the hardest decision** - But also the most important.

7. **Time-to-decision matters** - Fast failure >>> slow false hope.

---

## How These Scripts Will Save You

### Time
- One day to run all 4 methods instead of month of manual testing
- Parallel exploration instead of sequential guessing

### Money
- Knowing there's no edge before you trade live
- Avoiding months of losses from overfitted system

### Sanity
- Clear criteria instead of "does this look good?"
- Consensus instead of personal bias
- Honest assessment instead of wishful thinking

### Direction
- If edge exists: clear next steps
- If no edge: clear why and where to pivot

---

## Final Thought

These scripts are not magic. They won't create edge if none exists.

What they DO:
- Systematically explore
- Apply harsh criteria
- Show consensus
- Make fast decisions
- Give honest assessments

What they DON'T:
- Create edge
- Guarantee trading returns
- Eliminate market uncertainty
- Replace domain knowledge

**Use them to find real edge faster, and know when to pivot faster.**

That's the goal.
