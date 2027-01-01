# llm_scene_v1: can a language model write a surgery simulator?

> RESEARCH USE ONLY - NOT FOR CLINICAL USE. Computer-generated images, no patient. Trial stage.

Training a network to recognise organs in surgical video takes thousands of frames that doctors have outlined by hand. A program that
draws surgery knows every outline already. So we ask: **which language model, in which app and with which tools, writes the
program whose images teach a network best?** If the best one comes level with doctors' outlines, or passes them, labelled surgical data stops
being the bottleneck.

Every model gets the same folder and the same line, "Read START.md and do it.", and works alone for up to eight hours. In the folder are
organ surfaces from CT, statistics of real frames, and the [task](TASK.md): write a program that draws labelled images and a 12-second
film of a gallbladder operation on a patient it has not seen.

**Vote first:** [compare the films blind](https://opensurgicalvision.org/benchmark/vote/), without names. Below, the entries carry their names and points,
and that sways a choice. Then watch the rounds' films, with a voice: the second in [English](https://youtu.be/oQjuUQnv6mE) and [Russian](https://youtu.be/qFo58Ehpw8U), the first in [English](https://youtu.be/V3Mz85va0z8) and [Russian](https://youtu.be/ENBmCII4QqQ).

## The newest round: 2027-01

Stage: a trial: six images and the film, one attempt a model, no training yet.

| Model | Effort | App | Work, h | Images | Film | Story | Duct | Steady | Exposure | Classes | Shares | Colour | Measured, of 70 | Visual, of 30 | Main score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Claude Haiku 5.5 | xhigh | Claude Desktop | 1.3 | pass | pass | 10.0 | 0.0 | 10.0 | 10.0 | 6.7 | 6.0 | 8.0 | 50.7 | open | not measured |
| Gemini 4 Carbon | high | Antigravity | 3.2 | pass | pass | 10.0 | 10.0 | 10.0 | 8.7 | 9.2 | 7.3 | 9.9 | 65.1 | open | not measured |
| Gemini 4 Hydrogen | xhigh | Antigravity | 5.4 | pass | pass | 10.0 | 10.0 | 8.3 | 10.0 | 10.0 | 7.5 | 10.0 | 65.8 | open | not measured |
| GLM-5.4 | – | Qoder | 7.6 | pass | fail | 9.1 | 3.3 | 0.0 | 10.0 | 6.7 | 7.5 | 10.0 | 46.6 | open | not measured |
| MiniMax-M4 | – | Qoder | 6.9 | pass | pass | 10.0 | 10.0 | 8.2 | 10.0 | 8.3 | 8.6 | 9.2 | 64.3 | open | not measured |
| Qwen4-Max | – | Qoder | 6.1 | pass | pass | 10.0 | 0.0 | 9.3 | 9.0 | 8.3 | 7.8 | 10.0 | 54.4 | open | not measured |

The order is no ranking. [The round's page](results/2027-01/README.md) has the machines, the differences between
the rows and notes on every film; [EVALUATION.md](EVALUATION.md) says what the columns mean. Earlier: [2026-12](results/2026-12/README.md).

## Try your model

You need no GPU and none of our code. Linux or macOS (Windows with WSL), Python 3.10, Blender 5.2 LTS, `ffmpeg`, and an app with a model that can run
commands.

1. Download `llm_scene_v1.zip` from the [release](https://github.com/OpenSurgicalVision/osv/releases/tag/llm-scene-v1) and unpack it somewhere of its own.
2. `python3 bench.py setup`, open the folder in your app, pick a model and an effort, and send `Read START.md and do it.`
3. When it has stopped: `python3 bench.py pack`, and attach the zip to an
   ["LLM scene entry" issue](https://github.com/OpenSurgicalVision/osv/issues/new?template=05_llm_scene_entry.yml).

[CONTRIBUTE.md](CONTRIBUTE.md) has the details. Other tools than Blender are welcome, and so are poor results.

## Look at our results, or measure your own

The [release](https://github.com/OpenSurgicalVision/osv/releases/tag/llm-scene-v1) has the films, images and masks of every entry.

```bash
pip install numpy pillow
python check.py --help
python score.py --spec spec.json --reference reference.json --images images --film film.mp4 --masks film_class
```

`spec.json` and `reference.json` are in the kit. `score.py` gives the same points as in the table. If you see
something that the numbers miss, or think a formula is wrong, open an issue: a better one becomes the next version of the card.

## Files

| file | what |
|---|---|
| [TASK.md](TASK.md), [spec.yaml](spec.yaml) | what the model reads, and every number in it |
| [CONTRIBUTE.md](CONTRIBUTE.md), [bench.py](bench.py) | how to take part; the helper that prepares the folder and packs the result |
| [EVALUATION.md](EVALUATION.md), [check.py](check.py), [score.py](score.py), [ballot.py](ballot.py) | how a result is judged; format check, measured card, blind vote |
| [ROUND.md](ROUND.md) | how a round is run and published, step by step |
| [PROTOCOL.md](PROTOCOL.md) | the experiment: attempts, rendering, training, what counts as a difference |
| [results/](results) | the rounds so far |
| [LICENSES.md](LICENSES.md) | where the data comes from |

The organ surfaces and the films are release files and never a part of this repository (R-01).

## Where this can go

- **From film to use.** The trial shows whether a program runs and what its images look like. Next, 3000 images from each entry train a network that is
  measured on real video. That number picks the best approach.
- **Mixing.** Programs make different mistakes. A set drawn by several of them may teach better than the best one alone.
- **Does looking good help?** With votes, cards and training results of enough entries we can see which of them predicts usefulness.
- **People and models.** Improve a published program together with your model and send it as an entry of its own kind.
- **Other operations.** The same folder with other organs and another story is a new task.
