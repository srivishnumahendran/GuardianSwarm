# Learning backlog

Ideas that would strengthen the research or the app. None of them is claimed as done.

## Research (needs GPU time, so needs a budget decision)

1. **More training seeds.** Each recipe has one. Three to five per algorithm would show whether any ranking is real.
2. **Longer training.** 250,000 steps is short for this task. Continue one PPO run to 2 million before comparing algorithms again.
3. **Same recipe for all three.** The 12k runs differ from the 250k runs in reward shaping, start weights and simulator revision. A controlled comparison needs one configuration.
4. **More validation episodes.** Ten or twelve per check is noisy. Fifty would pick better checkpoints.
5. **Reward ablation.** Train with and without the closing-distance term to see what it teaches.
6. **Train without the safety filter**, or with a penalty that fades, to see how much the policy relies on it.
7. **Recurrent policies.** Intruders vanish from the input when out of range. A policy with memory could track them.

## App

1. Policy saliency: which of the 86 inputs moved an action. Needs the network's activations saved during a rollout.
2. Side-by-side replays for the lab policies.
3. Keyboard control of the 3D camera.
4. Re-run the IPPO validation on a T4 GPU to confirm that the 0.1606 vs 0.1333 difference is device drift.
5. Tighten the CSP's `style-src` to drop `'unsafe-inline'`.
6. A safer weight format (state dicts in `safetensors`) for the research tools, so checkpoints never need
   unpickling. Needs the original contributors' agreement, since it changes their files.

## Skills to deepen

- Off-policy evaluation and statistical tests for few-seed comparisons (stratified bootstrap, interquartile mean).
- Vectorised simulators, which would cut the evaluation time from an hour to minutes.
- WebGPU inference, to run the drone policies in the browser.
