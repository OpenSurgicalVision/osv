# Six language models write a surgery simulator

> RESEARCH USE ONLY - NOT FOR CLINICAL USE. Round `2026-12`, 2026-12-29, stage **trial**. Made by
> `osve bench round` from `round.yaml` and the entries' frames; do not edit by hand.

| Model | Effort | App | Work, h | Images | Film | Story | Duct | Steady | Exposure | Classes | Shares | Colour | Measured, of 70 | Visual, of 30 | Main score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Claude Opus 5.6 | xhigh | Claude Desktop | 2.0 | pass | pass | 10.0 | 0.0 | 10.0 | 10.0 | 7.5 | 8.5 | 9.9 | 55.9 | open | not measured |
| Claude Sonnet 5.6 | xhigh | Claude Desktop | 7.5 | pass | pass | 10.0 | 10.0 | 10.0 | 10.0 | 7.5 | 9.1 | 9.8 | 66.4 | open | not measured |
| Gemini 4 Neon | high | Antigravity | 3.2 | pass | pass | 10.0 | 10.0 | 10.0 | 10.0 | 10.0 | 8.3 | 10.0 | 68.3 | open | not measured |
| Gemini Helium | xhigh | Antigravity | 3.6 | pass | 353 / 360 | 9.6 | 8.8 | 0.9 | 10.0 | 9.2 | 8.5 | 9.8 | 56.8 | open | not measured |
| Kimi-K3.1-Pro | – | Qoder | 4.3 | pass | pass | 10.0 | 0.0 | 10.0 | 9.7 | 9.2 | 8.1 | 10.0 | 57.0 | open | not measured |
| Kimi-K3.2-Flash | – | Qoder | 6.7 | pass | pass | 10.0 | 0.0 | 7.8 | 0.0 | 6.7 | 9.0 | 9.9 | 43.4 | open | not measured |

The order is that of the round's file and no ranking. [EVALUATION.md](../../EVALUATION.md) says what each column is.

## What this round cannot say

- Which program's images teach a network best. That test comes next, and only it can name the best approach.
- Which model is stronger. Each had one attempt, the apps differ, and two had an older text of the task.
- That the anatomy is right. No surgeon has judged these films yet.

6 images an entry, 4 of them of patients that were not in the kit; 2 were rendered
twice, and every program gave the same masks again. The film's patient was not in the kit.

## Where it was rendered

| Model | Images on | Seconds an image | Film on | Film, minutes |
|---|---|---|---|---|
| Claude Opus 5.6 | Kaggle T4 | 2.1 | Kaggle T4 | 8.6 |
| Claude Sonnet 5.6 | Colab T4 | 6.25 | Colab T4 | 13.4 |
| Gemini 4 Neon | Colab T4 | 5.67 | Colab T4 | 27.1 |
| Gemini Helium | Colab T4 | 11.62 | Colab T4 | 60.0 |
| Kimi-K3.1-Pro | Colab T4 | 24.02 | CPU | 61.9 |
| Kimi-K3.2-Flash | CPU | 68.6 | CPU | 143.3 |

Compare times only between equal machines.

## Differences between the rows

- **Claude Opus 5.6, Kimi-K3.1-Pro:** had the older text of the task, which allowed Blender only. The others could use any tool; all of them chose Blender.
- **Claude Sonnet 5.6:** A smaller model of the same maker read one web page for it.
- **Gemini 4 Neon:** Rendered without OptiX, which Colab's machine has only in part.
- **Gemini Helium:** Our one-hour limit, which the task did not name, stopped the film at 353 of 360 frames.
- **Kimi-K3.1-Pro:** The film took over an hour on Colab, so it was rendered on a processor.
- **Kimi-K3.2-Flash:** Rendered on a processor, because its program needs a file that Colab's machine lacks.

## What to look at in the films

Notes by Claude Opus 5.6 (Anthropic), which also has an entry in this round, as has another model of its maker. They carry no points.

| Model | Second | Where | Note |
|---|---|---|---|
| Claude Opus 5.6 | 4.9 | gallbladder | The grasper holds the tip, and the gallbladder follows it |
| Claude Opus 5.6 | 7.3 | hook | The hook works at the edge of the fat, and smoke rises |
| Claude Opus 5.6 | 11.4 | connective_tissue | The duct should be here. The mask calls this part connective tissue |
| Claude Sonnet 5.6 | 4.6 | fat | Fat is one uneven, shiny mass, but a piece of it runs on like a tube |
| Claude Sonnet 5.6 | 8.6 | cystic_duct | The fat parts under the hook, and the duct appears |
| Claude Sonnet 5.6 | 11.4 | cystic_duct | The duct is in the close view, with a red artery beside it |
| Gemini 4 Neon | 2 | fat | Fat looks like smooth cushions |
| Gemini 4 Neon | 8.8 | cystic_duct | The duct is thick and easy to see |
| Gemini 4 Neon | 11.4 | gallbladder | The gallbladder has turned into a flat sheet |
| Gemini Helium | 2.6 | the whole picture | The whole picture flickers: brightness changes from frame to frame |
| Gemini Helium | 5.6 | gallbladder | The gallbladder is in two pieces, and the grasper lifts only one |
| Gemini Helium | 11.4 | cystic_duct | The duct is large and stays in the close view |
| Kimi-K3.1-Pro | 2 | liver | Organs are easy to tell apart. The light is that of a 3D editor |
| Kimi-K3.1-Pro | 8.6 | grasper | The grasper is off the gallbladder, which has not been lifted |
| Kimi-K3.1-Pro | 11.4 | fat | Fat is one smooth drop. No duct is in view |
| Kimi-K3.2-Flash | 2 | fat | Fat is loose balls, and some of them hang in the air |
| Kimi-K3.2-Flash | 8.6 | gallbladder | The gallbladder is stretched and grows pale |
| Kimi-K3.2-Flash | 11.4 | gallbladder | The gallbladder is nearly white, and only a sliver of the duct shows |
