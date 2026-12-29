# llm_scene_v1: try your model

> RESEARCH USE ONLY - NOT FOR CLINICAL USE. Version 1, trial stage.

How well does a language model, on its own, write a program that draws laparoscopic surgery? Every model gets
the same folder and the same one line. We render what it wrote, train a segmentation network on nothing
but those images, and measure the network on real video.

You need no GPU and none of our code. You need Linux or macOS (on Windows, WSL), Python 3.10 or newer,
[Blender 5.2 LTS](https://www.blender.org/download/lts/), `ffmpeg`, and an app with a model that can run
commands: Claude Desktop, Antigravity, Codex, Cursor, or any other.

## 1. Set up, once

Unpack the archive somewhere of its own, not inside another project, and run in it:

```bash
python3 bench.py setup
```

It finds Blender, makes a small Python inside the folder and closes the kit against changes. Give `--blender PATH` if
Blender is somewhere unusual.

## 2. Run a model

Open the folder in your app in a **new** conversation. Pick any model and any effort. Send one line:

    Read START.md and do it.

Then leave it alone until it stops: no hints, no answers, no "go on". The one exception is a question of the app
whether the model may use a tool. It may take up to eight hours and use eight
processor cores. It writes down which model it is, at which effort and in which app; if it cannot see that,
it asks you at the very end.

**Any tool is allowed**, and Blender is only the one that is there from the start: connect what you like before you
begin, such as a generator of 3D models or a game engine. The model lists what it used, and the list stands beside the
result. Connect only what you would let it use without watching: a connector acts with your account, and
some spend money. One thing is forbidden to all: images or videos of real operations, in any form.

The folder tells Claude Code to keep its shell off your other files. Other apps do not read these settings: use
the app's own sandbox, and do not switch off its questions on a computer with files you care about.

## 3. Send the result

```bash
python3 bench.py pack
```

This writes one zip beside the folder, in `llm_scene_v1_results`, and empties the folder for the next
model. In the zip are the program the model wrote, its notes, the list of its tools, the model, effort and app, and your system and number
of cores. Your conversation is not in it. Nothing is sent by itself: look into the zip, then attach
it to a new ["LLM scene entry" issue](https://github.com/OpenSurgicalVision/osv/issues/new?template=05_llm_scene_entry.yml).
If it is too large for that (GitHub takes 25 MB), put a link there. `--credit "Your name"` puts your name beside the result.

A poor result counts as much as a good one, so please send that too, and do not pick the best of several.

## What happens then

We read the program, render it on hidden patients and seeds, check it, and make the same 12-second video for every
model. If the model used something that cannot run on our side, such as a game engine, it renders the images itself, and
the result says so. The videos go side by side on one screen, with the model's name under each. Results that people
send are marked as such, because nobody else saw the conversation.

How the results are judged, with every formula, is in
[EVALUATION.md](https://github.com/OpenSurgicalVision/osv/blob/main/benchmarks/llm_scene_v1/EVALUATION.md). By sending a
result you agree that the program is published under Apache-2.0 and that images made with it may be published and
used for training. The sources of the data and their licences are in [LICENSES.md](LICENSES.md).
