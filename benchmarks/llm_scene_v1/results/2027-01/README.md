# Six more language models write a surgery simulator

> RESEARCH USE ONLY - NOT FOR CLINICAL USE. Round `2027-01`, 2027-01-01, stage **trial**. Made by
> `osve bench round` from `round.yaml` and the entries' frames; do not edit by hand.

| Model | Effort | App | Work, h | Images | Film | Story | Duct | Steady | Exposure | Classes | Shares | Colour | Measured, of 70 | Visual, of 30 | Main score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Claude Haiku 5.5 | xhigh | Claude Desktop | 1.3 | pass | pass | 10.0 | 0.0 | 10.0 | 10.0 | 6.7 | 6.0 | 8.0 | 50.7 | open | not measured |
| Gemini 4 Carbon | high | Antigravity | 3.2 | pass | pass | 10.0 | 10.0 | 10.0 | 8.7 | 9.2 | 7.3 | 9.9 | 65.1 | open | not measured |
| Gemini 4 Hydrogen | xhigh | Antigravity | 5.4 | pass | pass | 10.0 | 10.0 | 8.3 | 10.0 | 10.0 | 7.5 | 10.0 | 65.8 | open | not measured |
| GLM-5.4 | – | Qoder | 7.6 | pass | fail | 9.1 | 3.3 | 0.0 | 10.0 | 6.7 | 7.5 | 10.0 | 46.6 | open | not measured |
| MiniMax-M4 | – | Qoder | 6.9 | pass | pass | 10.0 | 10.0 | 8.2 | 10.0 | 8.3 | 8.6 | 9.2 | 64.3 | open | not measured |
| MiniMax-M4, cut short | – | Qoder | 3.1 | pass | pass | 10.0 | 8.8 | 8.4 | 10.0 | 9.2 | 8.5 | 10.0 | 64.9 | open | not measured |
| Qwen4-Max | – | Qoder | 6.1 | pass | pass | 10.0 | 0.0 | 9.3 | 9.0 | 8.3 | 7.8 | 10.0 | 54.4 | open | not measured |
| Gemini 4 Neon, earlier round | high | Antigravity | 3.2 | pass | pass | 10.0 | 10.0 | 10.0 | 10.0 | 10.0 | 8.3 | 10.0 | 68.3 | open | not measured |

The order is that of the round's file and no ranking. [EVALUATION.md](../../EVALUATION.md) says what each column is.

## What this round cannot say

- Which program's images teach a network best. That test comes next, and only it can name the best approach.
- Which model is stronger. One attempt of each counts, and the apps differ.
- That the anatomy is right. No surgeon has judged these films yet.

6 images an entry, 4 of them of patients that were not in the kit; 2 were rendered
twice, and every program gave the same masks again. The film's patient was not in the kit.

## Where it was rendered

| Model | Images on | Seconds an image | Film on | Film, minutes |
|---|---|---|---|---|
| Claude Haiku 5.5 | CPU | 1.0 | CPU | 4.0 |
| Gemini 4 Carbon | CPU | 16.2 | CPU | 107.6 |
| Gemini 4 Hydrogen | CPU | 22.07 | CPU | 107.2 |
| GLM-5.4 | CPU | 30.18 | CPU | 286.1 |
| MiniMax-M4 | CPU | 27.33 | CPU | 84.8 |
| MiniMax-M4, cut short | CPU | 19.28 | CPU | 107.8 |
| Qwen4-Max | CPU | 22.43 | CPU | 204.4 |
| Gemini 4 Neon, earlier round | Colab T4 | 5.67 | Colab T4 | 27.1 |

Compare times only between equal machines.

## Differences between the rows

- **Claude Haiku 5.5:** The first program without Blender. It draws every pixel itself, on the processor.
- **Gemini 4 Carbon:** The app's usage limit stopped it for about twelve hours. That time is not counted.
- **GLM-5.4:** The app hung for more than three hours after the work was done. That time is not counted.
- **MiniMax-M4:** The second attempt. The service's own filter cut the first one short.
- **MiniMax-M4, cut short:** The service's own filter refused a picture that the model had rendered, and cut the attempt short.
- **Gemini 4 Neon, earlier round:** Rendered without OptiX, which Colab's machine has only in part.
- **GLM-5.4:** the film fails the check: dissection: hook in view in 51% of its frames.
- **Gemini 4 Neon, earlier round:** measured again as a check of the numbers.
- **MiniMax-M4, cut short:** its provider broke this attempt off. The full attempt that repeats it is the model's result.

## What to look at in the films

Notes by Claude Opus 5.6 (Anthropic), the maker of which also has an entry in this round. They carry no points.

| Model | Second | Where | Note |
|---|---|---|---|
| Claude Haiku 5.5 | 2 | fat | Fat is one smooth ball beside the gallbladder |
| Claude Haiku 5.5 | 6.7 | grasper | The grasper has slid to the edge of the liver and holds nothing |
| Claude Haiku 5.5 | 11.4 | fat | The ball of fat has shrunk, but no duct is in view |
| Gemini 4 Carbon | 2 | fat | A ball of fat fills the middle. The gallbladder beside it is small |
| Gemini 4 Carbon | 6 | grasper | The grasper has come off the gallbladder and holds nothing |
| Gemini 4 Carbon | 11.4 | cystic_duct | The duct is thick and joins the gallbladder, but its middle is hidden under the liver |
| Gemini 4 Hydrogen | 5.5 | gallbladder | Once it is grasped, the gallbladder is as flat as a leaf |
| Gemini 4 Hydrogen | 9 | cystic_duct | The hook works right at the duct, and the fat around it parts |
| Gemini 4 Hydrogen | 10.5 | fat | The hook has left, and the fat has closed over the duct again. A moment later it parts in one jump |
| GLM-5.4 | 2 | the whole picture | The round edge of the picture jumps in every frame, and so does the fat |
| GLM-5.4 | 7.33 | hook | Only the shaft of the hook is seen, and in half of this part it is gone |
| GLM-5.4 | 11.4 | cystic_duct | The duct is a short stub at the fat, apart from the gallbladder |
| MiniMax-M4 | 4.7 | blood | A flap flails over the gallbladder: blood in the mask, liver to the eye |
| MiniMax-M4 | 8.5 | hook | The hook's tip is right under the gallbladder, next to the grasper |
| MiniMax-M4 | 11.4 | cystic_duct | Only a short piece of the duct is in view, under a pink strand |
| MiniMax-M4, cut short | 5 | gallbladder | The grasper holds the gallbladder, which is very small in the picture |
| MiniMax-M4, cut short | 8 | hook | The hook misses: its tip is over the liver, above the gallbladder |
| MiniMax-M4, cut short | 11.4 | cystic_duct | The duct is in the close view and joins the gallbladder |
| Qwen4-Max | 5 | gallbladder | The gallbladder is a small grey lump, and the grasper stops just short of it |
| Qwen4-Max | 8 | hook | The tip of the hook is hidden behind the bowel, and only the shaft is seen |
| Qwen4-Max | 11.4 | gi_tract | The bowel covers the middle of the close view. No duct is in view |
| Gemini 4 Neon, earlier round | 2 | fat | Fat looks like smooth cushions |
| Gemini 4 Neon, earlier round | 8.8 | cystic_duct | The duct is thick and easy to see |
| Gemini 4 Neon, earlier round | 11.4 | gallbladder | The gallbladder has turned into a flat sheet |
