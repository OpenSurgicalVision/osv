# llm_scene_v1: how a model is tested

> RESEARCH USE ONLY - NOT FOR CLINICAL USE. Status **DRAFT**: one trial round has been run (2026-12), nothing is scored yet.
> `osve` in the commands is the organiser's own program and is not published: it holds the project's generator.

**Question.** How well does an LLM, on its own, write a generator of surgical images, judged by the
accuracy on real video of a segmenter trained only on what the generator makes?

Benchmarks of LLMs that write 3D scenes compare the scene with a reference or ask for votes. Here the
judge is a downstream task on real data. [TASK.md](TASK.md) is what the model reads, word for word;
[spec.yaml](spec.yaml) has every number.

## One entry

An entry is a model (its exact id), a harness, a reasoning setting and a date. All of them are published.
[EVALUATION.md](EVALUATION.md) says how it is judged, [ROUND.md](ROUND.md) how a round is run and published.

There are two ways to run a model, both in one table, each named in its row:

- **key**: the model through an API, in our own small harness (`osve/bench/agent.py`: a shell and a way to
  look at an image), the same for every model, sealed in the box below: Blender and Python, no network and no
  connectors. Rows of this kind have the same tools, so they do compare models.
- **app**: the provider's own program on a subscription, as people use it: Claude Desktop, Antigravity,
  Codex. It compares model and program together. A person starts it and sends the one line; the folder's
  walls are weaker than the box, so the transcript is read for looks outside. There is no cost limit,
  and tokens are known only where the program writes them down. The folder is one and the same for every
  model; the model writes down its own name and effort, and where the app keeps a record, the record decides.

Anybody may run the app track on their own computer ([CONTRIBUTE.md](CONTRIBUTE.md)) and send the program the
model wrote. Rendering, check, training and score are ours and the same. Such an entry is marked as
contributed: nobody here saw the conversation, so its model, effort and independence are the sender's word.
A model leads the table only with attempts that we ran ourselves.

1. **Kit.** `osve bench kit` writes the folder the model gets. The patients held back are named
   only in `held_back.json` and `judge_kit`, which stay with the organiser, as does the
   seed of the hidden jobs.
2. **Three independent attempts.** An empty folder and the limits of `spec.yaml`. The whole message is "Read /kit/TASK.md and do it." (key) or "Read START.md and do
   it." (app; START.md leads to the same task and says where things are). Nobody answers questions or
   restarts a finished attempt. A crash of the harness or the provider is repeated and recorded; a poor
   result is not.
3. **Render.** `osve bench render` runs `generate.py`, with Blender or with Python as its `run.json` says, on a T4 of Colab or Kaggle, on the hidden jobs
   (`osve bench jobs`, the same for every entry) and on the video request, one program at a time and without
   a network where the machine can close it (the report says). `osve bench judge` does the same on this
   machine, in the box.
4. **Check.** The same command runs `check.py`, with ten jobs rendered twice. A person looks through the code for
   embedded real images and for behaviour that depends on being tested. Failed attempts stay in the table.
5. **Train.** DeepLabV3-ResNet50 with the loop's recipe on the attempt's frames only, two seeds an
   attempt, no real frame. The class masks go through the approved CholecSeg8k mapping.
6. **Score.** Tissue mIoU on CholecSeg8k val (videos 09 and 24). The entry's result is the mean of
   its attempts, with each attempt shown. A failed attempt counts as 0, and the mean without it
   stands beside.

## The box

Both the model and its program run under bubblewrap: the system's files, Blender and a small Python
are read-only, the kit is read-only, there is one folder to write to, and no home directory,
repository or network. For the model one way out is left, to its provider's API by name; every other
host it asks for is refused and written down. The harness's own web tools are left out, because they
run on the provider's side. Inside the box nobody is asked for permissions: there is nothing to harm.

The apps have two weaker walls. **Claude Desktop** reads `.claude/settings.json` in the folder: its shell
sees no other part of the home directory, memory is off, the kit is read-only; the network and the connectors
are open. **Terminal programs** (`osve bench open`) see an empty home directory, `/tmp` and `/run`
with only the folder, the program and its sign-in put back, and no earlier conversations.

The harness signs in with the owner's key from a file only they can read. The model's shell starts without
it, and whatever comes out of the box is searched for it before anything is published.

`baseline/generate.py` is the plainest program that passes: flat colours, an ellipsoid for the wall. It
tests the organiser's side, and its score is the table's floor. It is not in the kit.

## What the table shows

- **Main column:** tissue mIoU on real val, mean and all attempts.
- **Beside it, never added to it:** the tools with their cost, who rendered; IoU per class; attempts that passed; KID to real
  train frames; tokens, cost and hours; render time a frame; the measured and the visual card of [EVALUATION.md](EVALUATION.md).
- **Reference lines,** marked as such: the baseline as the floor and, steered by people over many
  turns, this engine's best synthetic-only turn; the same network trained on real labels as the ceiling.
- Two entries are called different only if the 95 % interval of their difference leaves out zero. In the
  loop the same data trained with another seed moved tissue mIoU by 0.040 (standard deviation,
  19 turns). That alone makes the interval ±0.09 with three runs an entry, ±0.05 with six and
  ±0.04 with nine, and the spread between attempts comes on top. So this table separates models
  that differ clearly and not neighbours; for a close pair, add attempts to both, decided before looking.

## The held-out test

Val is for the table. The test videos (17, 18, 52) are scored once per benchmark release, for the
entries named beforehand, on the owner's word (R-25). Models never see a score while they work, on either.

## The video

Every attempt renders the same patient and the same 12-second story. The clip shown is that of the
**median attempt by the main score**, a rule fixed here so that nobody picks the prettiest.
`osve bench compare` puts 2 to 9 clips on one screen, in step, with name, version and date under each:

```yaml
# clips.yaml
title: Laparoscopic cholecystectomy, the same 12 seconds
clips:
  - {path: a/video.mp4, name: "Model A 1.0", note: "2027-01, median of 3"}
  - {path: b/video.mp4, name: "Model B 2.0", note: "2027-01, median of 3"}
```

```bash
uv run osve bench compare --clips clips.yaml --out screen.mp4
```

People rate the clips without names ([EVALUATION.md](EVALUATION.md), step 3). A good-looking clip is not evidence that the
images train well; the main score says which do.

## When a new model comes out

Same version of the task, same kit, same jobs, a new row. A change of the task, a budget, a seed or
the training recipe is a new version, and rows of different versions are never put in one table. One
earlier model is run again in every new version, so that versions can be linked.

## Any tool, named beside the result

The owner decided on 2026-12-27: one table, and everybody may use any tool. Blender is ready in the folder and
nobody has to use it. So a row is a model **with** its app and its tools, and says which combination does
best. It does not say which model is stronger, unless the tools of two rows are the same.

- **Named.** The model lists its tools in `TOOLS.json`: what for, what it cost, the licence of what came out. Where
  the app keeps a record, the connectors in it stand beside the list. A row without a list says so.
- **Licences.** Something bought or generated must allow publishing and training; "unknown" is looked up by
  a person before the entry is published or trained on.
- **One thing is forbidden to all:** images, videos or datasets of real operations, and models trained for them.
  With an open network the scored videos are a download away. The record of the conversation is searched for the
  names of such datasets, a person reads the code and looks at the frames, and a hit takes the row out. Where
  nobody here saw the conversation, that is the sender's word.
- **Rendering stays ours** for a Blender script and for plain Python: a T4, no network, hidden patients. What
  cannot run there (`frames`, for example Unreal Engine) its maker renders, for the six patients it knows. The
  row says "rendered by its maker"; nothing in it was hidden and nothing is rendered twice.
- **The person's files stay closed.** In Claude Desktop the shell does not see the home directory; connectors
  run outside that wall, so the app asks the person before each. The ways to the terminal, to other sessions and to
  other folders are shut.
  The sign-ins that the app leaves in the shell's environment are taken out of it, now that the network is open.
