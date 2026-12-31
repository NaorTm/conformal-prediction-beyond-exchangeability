# Three-speaker rehearsal guide

**Keep this guide for the team.** The submission archive already contains the report, presentation and software. This guide follows the 15-minute version. Assign names to the three speaking roles before rehearsing.

## Five minutes per speaker

| Time | Slides | Speaker | Main question |
| --- | --- | --- | --- |
| 0:00–5:00 | 1–5 | 1 | Why do ranks give coverage, and why weight both parts of the prediction? |
| 5:00–10:00 | 6–10 | 2 | When can we safely discard old data, and what went wrong on electricity? |
| 10:00–15:00 | 11–15 | 3 | How much history should we restore, and what does the audience predict? |

**Before class.** Extract the ZIP. Open the deck in PowerPoint and the [offline demo](software/demo.html) in a browser on the screen the audience will see. Press **3** to load step 1,541 with the response hidden. Return to the slides. Check how to switch windows on the projector. No internet or Python installation is needed for the demo. The full numerical experiments can take several minutes and should be run separately.

### Speaker 1 · The paper

Start with a transfer between two states. How much uncertainty surrounds the next transfer if prices have just shifted? On slide 2 explain why 50 observed errors need rank 46. At slide 3 point to the first 20 steps. On slides 4 and 5 explain the extra unit of weight at infinity, then the difference between moving the center and changing the radius. The numbers on slide 5 are from the paper. Our independent implementation is within 0.19 percentage points on every coverage cell.

**Handoff at 5:00.** “We have seen what weighting buys in the simulation. What can we still guarantee when the distribution changes?”

### Speaker 2 · The hard restart

Explain the swap bound in words before introducing total variation. A recent observation helps only if swapping it with the test observation changes the score distribution very little. The procedure fits on odd rows, calibrates on even rows, and compares 52 older training rows with 12 recent rows. A rolling peak above 8 moves the cut. Retain the most recent cut until a new peak is detected. The models never receive the jump dates.

On slide 9 explain why both methods have low coverage immediately after a jump. On slide 10 make the cost of a bad fit concrete. On electricity the hard method missed 390 times, versus 305 for the baseline, and five extreme score increases account for about two thirds of the net penalty. We do not know the exact cause of those five misses. We test one possible mechanism by shrinking the fourth feature in a simulation.

**Handoff at 10:00.** “A new fit can forget an obsolete relationship. It can also lose almost all the evidence for a slope. How much history should we put back?”

### Speaker 3 · The guard and live example

At slide 11, use the weakest direction as a worked example. The newest observations retain 1.24% of full information along one combination of features. To reach a 10% minimum, restore (0.10 − 0.0124) / (1 − 0.0124) ≈ 8.87% of every older row’s decayed weight. Ten percent is a floor on information. Eight point eight seven percent is the weight multiplier that reaches it here.

#### Slide 12 · The 85-second demonstration

| Time | Action | What to say |
| --- | --- | --- |
| 11:00–11:15 | Switch to the browser. Press **3**. | “The fourth predictor has just returned after 40 quiet observations. Which intervals do you think will cover the response?” |
| 11:15–11:30 | Point to the three ranges. Take a vote. | “The shortest interval comes from the hard restart. Its center is very different. Does that make you uneasy?” |
| 11:30–11:50 | Press **Space**. | “The response is −0.543. Both the baseline and the guarded interval cover. The hard restart misses by more than six units.” |
| 11:50–12:10 | Click **5%**, then **10%**. | “At 5% the guarded upper end falls to about −0.82. That is too low. Changing the floor changes both the center and the width.” |
| 12:10–12:25 | Return to PowerPoint and advance. | “One example can be lucky. What happens across all 400 returns?” |

**Backup if switching windows fails.** Keep slide 12 visible. Ask for the vote and reveal −0.543 aloud. It is inside [−3.11, 4.58] and [−5.98, 0.81], outside [−12.35, −7.20]. The speaker notes have the same values.

**Optional examples for questions.** Key **1** shows step 501 before there is evidence of the jump, when all three miss. Key **2** shows step 571 when all three cover. The baseline is 7.18 units wide and each restart is 3.88. Press **Space** after each preset to reveal. Keys **←** and **→** step through observations.

**Close by 15:00.** At 1% scale, hard covered 102/400 and guarded covered 387/400. Mean width rose from 4.83 to 7.17. At full scale both covered 371, with the hard rule narrower. Electricity reached 91.18% under the guard, while the baseline scored better. Daily rentals reached 89.70% under the guard. The takeaway is that forgetting can help after a change when recent observations still support the fit.

## Questions about the extension

**Why not just keep 10% of all old weights?** That control covers 391 of the 400 hardest returns, slightly more than the adaptive rule. The adaptive rule uses the hard restart when the design is adequate. On ordinary jumps its score was 4.787 versus 4.898 for the fixed alternative. It avoids some unnecessary width.

**Does the new proof guarantee coverage?** It limits leverage relative to the full fit. For coverage we still need conditional exchangeability or a small swap penalty. The return test deliberately violates the assumption that the past scores look like the next one.

**Why choose the 10% floor?** For positive definite full information, it caps leverage at ten times the full-design value. We also report 5% and 20%. The 5% floor has a better mean score at the hardest return despite missing the illustrated response. We did not optimize the floor on that example.

**Why 200 paths if there are 400 returns?** Both returns on the same path share a history. We first average within each path, then compare methods on the same path and use those 200 paired differences to calculate uncertainty. Six severity levels share draws too.

**Is there a new general algorithm in the paper?** The paper supplies the weighted split rule and discusses post-change training. Our contributions are a specific training-only cutoff shared by fitting and calibration, and a method for restoring enough old weight to protect the weakest direction. These are project proposals. We do not claim that no similar method exists in the literature.

---

## How Lectures 1–5 lead to the project

Use this as a companion to the 15-minute talk. Page numbers refer to the supplied lecture PDFs. The paper is Barber, Candès, Ramdas and Tibshirani, *Conformal Prediction Beyond Exchangeability*, version 5.

## Lecture 1 · Exchangeability and split prediction

**Pages 1–10.** A sequence is exchangeable if every permutation has the same joint law. Independent, identically distributed observations are one example. A model trained on a separate subset can score a calibration example and a test example by the same rule. Absolute errors then have exchangeable ranks when the pairs are exchangeable conditional on fitting.

**The link to this project.** The fitted regression gives the center. Calibration determines the radius. Holding out even observations protects the calibration ranks from training and from the change detector. With a time series, separation alone cannot establish exchangeability.

**Pages 11–19.** A regression interval has length, a classification set has cardinality and an outlier test has a false alarm rate. Each application uses a score and a calibration distribution. Its usefulness depends on how well the score distinguishes plausible outcomes. The project reports interval width and missed distance along with coverage.

## Lecture 2 · Quantiles and conformalized quantile regression

**Pages 1–12.** With m calibration scores and miscoverage α, take the smallest score at rank ceil((m + 1)(1 − α)). Include equality. If the rank equals m + 1, the cutoff is infinite. This accounts for the unobserved test score. For m = 50 and α = 0.1 the rank is 46. With distinct exchangeable scores, the exact coverage in this example is 46/51, about 90.2%.

**Pages 13–35.** A single absolute-error cutoff makes all intervals around the same frozen fit equally wide. Quantile regression estimates a lower and an upper conditional quantile using pinball loss. CQR calibrates the larger of lower(x) − y and y − upper(x). A positive quantile widens the raw interval and a negative one shrinks it. CQR can allocate width differently across x.

**The link.** The paper allows general scores in Appendix A. The project keeps the residual score fixed so that a change in width can be attributed to the way history enters the fit and calibration. Weighted CQR would be a separate experiment.

## Lecture 3 · Conditional coverage and covariate shift

**Pages 1–5.** Marginal coverage can conceal a poorly covered region. The lecture searches for low coverage in sufficiently populated feature slabs. It also describes separate lower and upper tail calibration. The project uses predefined time windows around changes as a diagnostic. These are empirical windows, with no distribution-free conditional guarantee.

**Pages 6–16.** Under pure covariate shift the feature distribution changes while the conditional response law stays the same. Weighting by the target-to-source feature density ratio corrects for this shift under the stated assumptions. A classifier can help estimate that ratio. The test weight belongs in the denominator.

**The link.** In the jump simulation X stays standard Gaussian. The ratios would be one, yet Y given X changes sharply. The paper uses age weights and bounds how much coverage may deteriorate under departures from exchangeability. The project adds a cutoff learned from the training stream alone.

**Pages 17–23.** Inverse-probability classification scores each proposed label y by 1 − p(y given x). Separate cutoffs by true label can address label-conditional coverage when exchangeability holds within each class. The response in the current study is continuous.

## Lecture 4 · Adaptive classification, full conformal and tests

**Pages 1–20.** A fixed probability threshold may exclude every label on a hard input. An adaptive score sorts the class probabilities, accumulates mass through the candidate class, and subtracts a uniform random fraction of the candidate probability. Calibrating that score lets ambiguous inputs receive larger sets. The randomization controls the discrete boundary of a label set.

**Pages 21–33.** Full conformal temporarily adds each candidate response to the sample, refits symmetrically and compares the proposed score with the augmented scores. Its p-value counts scores at least as extreme as the proposed score, including the test point. Retain candidates with p greater than α. The same test logic underlies conformal outlier detection.

**The link.** In the paper, the randomized swap for a nonsymmetric full fit serves a different purpose from boundary randomization in classification. The fit may treat rows differently, so the paper draws one index using normalized conformal weights and exchanges its fitting tag with the test tag. In split conformal neither calibration rows nor the test point participate in fitting, so this swap cannot change the fit. See equations (11), (17) and (18).

## Lecture 5 · Data reuse and its cost

**Pages 3–19, 35–36.** Fitting and calibrating on the very same rows can make residuals misleadingly small. Ordinary jackknife uses leave-one-out errors around a single full-data prediction. An unstable learner can invalidate it. Jackknife+ pairs each held-out error with the matching leave-one-out prediction at the test x, then takes corrected quantiles of the endpoints. Under exchangeability and symmetry the standard worst-case guarantee is at least 1 − 2α. CV+ uses K fold fits and has a finite-sample correction in the lecture’s theorem.

**The link.** Appendix B of the paper extends jackknife+ beyond exchangeability. Its bound has the 2α term and a swap penalty involving a matrix of leave-two-out residuals. Split conformal is a good fit for an experiment that makes 1,900 forecasts per path and needs a clean separation between the detector and the calibration data.

## Questions to rehearse

**What did the project add to the paper?** Equation 14 already discusses training after a change. The project specifies a rolling regression comparison and shares its estimated boundary with calibration. The ablations change only one side at a time. After jumps the combined rule scored 4.775, versus 5.624 for restarting the fit alone and 5.467 for restarting calibration alone. Lower is better.

**Why is the cutoff finite?** The test contributes a unit mass. A finite cutoff needs W ≥ (1 − α)/α, which equals 9 at 90%. After a restart the 11 available even rows have a combined weight of approximately 9.77 in the least favorable case. The argument would need revisiting at 95%, where the required weight is 19.

**How does the bound survive a data-dependent restart?** Condition on the odd training rows observed before this prediction. The model and all calibration weights are fixed given those rows. If calibration and test observations remain exchangeable under this conditioning, the swap penalty vanishes. If they are dependent, the conditional penalty may be large. Selecting a threshold by inspecting calibration errors would require a different justification.

**Which result deserves the most caution?** Average coverage on the jump paths was 91.00%, but the first 20 steps covered only 62.7%. Ordered electricity coverage fell to 88.34%. The guard raises ordered electricity coverage to 91.18%. The baseline still has the best interval score on that series.

**How should I demonstrate the code?** Use the offline demo first. For a code question, show the old_weight and weakest_fraction functions in conformal.py, then the separate computation in sensitivity.py. The exact commands and CSV definitions are in README.md.
