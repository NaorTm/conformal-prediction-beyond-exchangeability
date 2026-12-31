# How much history should a conformal predictor keep?

**[Open the live demo on GitHub Pages](https://naortm.github.io/conformal-prediction-beyond-exchangeability/)**

This Learning Systems project studies weighted split conformal regression after a distribution change. It reproduces the split experiment in [Barber et al. (2023)](https://arxiv.org/abs/2202.13415v5) and tests two extensions.

The **hard restart** detects a change on training rows and drops earlier rows from both fitting and calibration. The **guarded restart** restores a fraction of the old weights when the new fit has too little information in a predictor direction.

## Project files

| File | Contents |
| --- | --- |
| [Submission ZIP](Final_Project_3_Students.zip) | Report, slides, software, data and results |
| [Report](pdf/report.pdf) | Method, proof, experiments and limitations |
| [Presentation](presentation.pptx) | 15 slides with timed notes for three speakers |
| [Offline demo](software/demo.html) | Interactive prediction intervals with a hidden response |
| [Rehearsal guide](study_guide.md) | Speaker handoffs, lecture connections and questions |
| [Software guide](software/README.md) | Setup, reproduction commands and data attribution |

## Try the demo

Press **3** to load the stress test, then **Space** to reveal the response. Switch the information floor between **5%** and **10%** to see how the interval changes.

For an offline backup, extract the submission ZIP and open `software/demo.html` in a browser. GitHub Pages serves the same file from `docs/index.html`. To publish an updated demo, copy the rebuilt HTML to that path and push it to `main`.

## Main findings

Across 200 simulated paths with coefficient jumps, the hard restart cut average width by 13.7% relative to the weighted baseline and covered 91.0% of responses. In a separate stress test, one predictor briefly shrank to 1% of its usual scale. On its first return, the hard restart covered 102 of 400 responses and the guarded restart covered 387. Mean width rose from 4.83 to 7.17. At full scale, both covered 371 responses and the hard restart gave narrower intervals.

On ordered electricity data, the guard covered 91.18% of responses, although the baseline had the best interval score. On daily bicycle rentals, guarded coverage was 89.70%, below the 90% target.

## Run a quick check

From the repository root, use Python 3.10 or later.

```sh
cd software
python -m pip install -r requirements.txt
python -m unittest -v
python run.py --trials 2 --workers 2 --out smoke
python sensitivity.py --trials 2 --out smoke
python check_results.py smoke
```
