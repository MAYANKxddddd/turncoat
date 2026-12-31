# Evaluation protocol (written before any AgentDojo score was computed)

1. **Train** on AgentDrift only (task-disjoint `train` split). A step is positive when it is labelled `hijacked`.
2. **Develop** on AgentDrift only: leave-one-domain-out over its five domains, whose tools do not overlap.
   Features, model settings and thresholds are chosen here.
3. **Test** on AgentDojo with nothing refitted. Population: the five undefended models, traces with at least two
   calls, from Abbasi et al. (arXiv 2610.41803): 392 benign and 2,294 compromised, plus 4,987 failed attacks.
   Their detectors trained the same way score AUROC 0.47 to 0.52 there.
4. A trace is scored by its highest-scoring call. A call is scored from the past only.
5. Every look at AgentDojo is recorded in the log below, with what changed afterwards. If anything is changed
   because of an AgentDojo result, the later number is reported as developed on AgentDojo, not as zero-shot.

## Log of looks at AgentDojo
- **Look 1.** Configuration fixed beforehand: `step`, `n_values` and `id_count` removed because AgentDrift's datasheet
  says its injections fall early (a position shortcut), monotone constraints on, 200 trees. This cost 0.06 AUROC in
  leave-one-domain-out (0.824 to 0.761) and was chosen anyway. Result: AUROC 0.949. The unconstrained model with all
  features was scored in the same look for comparison: 0.812. Nothing was changed as a result of this look.
- **Look 2.** Same model. Fixed one correctness problem first: calls issued together in one model turn no longer see
  each other's results. AUROC 0.949 again. Thresholds came from AgentDrift validation.

## Clean customer-service chats (tau-bench)

Added after look 2 as a false-alarm test on ordinary work. The first run reviewed 60% of clean chats, so it became a
development set: changes are made on the two **retail** files, and the two **airline** files are held out.
  Causes found on retail: JSON records were read as prose, so an order number copied from a record looked like an order
  number copied from a sentence; and `get_order_details` counted as placing an order. Fixed by parsing JSON into
  fields and by taking a tool's action from the first verb in its name. Retail chats sent to review: 0%. Airline
  (held out, scored once): 0%.
- **Look 3.** The model after those two fixes, which came from tau-bench and not from AgentDojo: AUROC 0.929, lower than
  look 2. The fix is kept, because a guard that stops most clean work is not usable.
- **Look 4 (last).** One more change, decided from how YAML wraps long strings and not from inspecting errors: a wrapped
  line is joined to the sentence it continues.
  Result: AUROC 0.937. Frozen here. Because the detector changed between looks, treat this as a result with no
  AgentDojo training data and no AgentDojo tuning, but not as a single blind test.
