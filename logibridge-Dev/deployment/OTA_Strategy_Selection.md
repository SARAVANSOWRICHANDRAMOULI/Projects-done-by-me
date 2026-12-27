**OTA Strategy Selection**
----------------------------

FreightBridge updates its deployed model every 6 weeks, and the production artifact is a 280 KB INT8 TFLite file delivered over M2M SIM links that cost ₹0.10/MB across an 85-truck pilot fleet. The assignment asks for evaluation of three OTA strategies—full replacement, canary rollout, and shadow mode—so the decision must consider both bandwidth cost and operational risk in a safety-critical cold-chain setting with intermittent rural connectivity.

**Update cost calculation**
----------------------------

First, the bandwidth cost per truck is very small. A 280 KB model is approximately 0.2734 MB, so the transmission cost per truck per update is:
                            **0.2734 × 0.10 ≈ ₹0.02734** 
 
For all 85 pilot trucks, a full-fleet update costs about 
                            **85 × 0.02734 ≈ ₹2.3285**
                            
So a full update cycle for the entire pilot fleet costs only about ₹2.32 in raw mobile-data charges for the model file itself. The data cost is tiny, but the rollout strategy still matters because the main risk is not bandwidth expense; it is deployment safety across intermittently connected trucks.

Strategy 1: Full replacement
----------------------------

In a full replacement strategy, all 85 trucks receive the new model at the same time. The total bandwidth cost is still only about ₹2.32 per cycle, which is negligible. However, this strategy is risky because if the new model has a bug, calibration issue, or unexpected drop in Class 2 recall, the entire pilot fleet is affected immediately. For a cold-chain system, that is too aggressive because a single bad model could suppress warnings or fail to detect a refrigeration issue in real time.

Strategy 2: Canary rollout
--------------------------

In a canary rollout, the model is deployed first to a small subset of trucks, here 10 trucks, and only expanded after monitoring the result. The cost for the first phase is:

10×0.02734 ≈ ₹0.2710

If the rollout succeeds and the model is later extended to the remaining 75 trucks, the total eventual cost is still the same full-cycle cost of about ₹2.32. The advantage is operational safety: the system can be validated on real routes, across real network gaps, before affecting the whole fleet. For a rural cold-chain deployment with patchy connectivity, this staged approach is much safer because it limits blast radius while still allowing fast feedback.

Strategy 3: Shadow mode
-----------------------

In shadow mode, the new model runs in parallel with the current production model, but its decisions are not used for control actions until validated. This is the safest way to compare behavior, because it produces side-by-side outputs without changing live decisions. The cost can be roughly similar to a canary deployment if only the model is copied to some trucks, but in practice shadow mode often means extra runtime overhead and duplicate logging, not just bandwidth. It is excellent for validation, but it is slower to operationalize because the new model is not acting as the primary decision-maker yet.

Recommended strategy

The best recommendation is **canary deployment**, with 10 trucks updated first, followed by monitored expansion to the remaining fleet. This gives a good balance between safety and practicality. The raw bandwidth cost is negligible, so the decision should be driven by risk control rather than by cost alone. A canary rollout lets FreightBridge verify the new model on live roads, under real temperature and connectivity conditions, before exposing all 85 trucks to a potentially faulty update.

Why not full replacement
------------------------

Full replacement is too risky for a safety-critical cold-chain system. If the updated model has lower recall for the Critical class or behaves unpredictably under noisy sensor conditions, the entire fleet could be affected at once. In a logistics environment where a missed alert can lead to vaccine spoilage or shipment rejection, that is an unacceptable deployment risk even if bandwidth cost is low.

Why not shadow mode
-------------------

Shadow mode is valuable for validation, but it is not the best primary OTA strategy for regular 6-week updates. It delays actual adoption because the model is still running in observation mode rather than live production mode. For FreightBridge, which needs practical fleet-scale operations, shadow mode is better as a pre-deployment test phase inside canary rollout, not as the final deployment strategy.

Final position
--------------

For FreightBridge, **canary rollout is the right OTA strategy**. It respects the safety-critical nature of cold-chain monitoring, it works well with rural and intermittent connectivity, and it keeps the operational risk low while still allowing model updates every 6 weeks. Full replacement is too blunt, while shadow mode is too passive for routine deployment.