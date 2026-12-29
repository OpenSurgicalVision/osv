# Task: write a generator of synthetic laparoscopic surgery images

> RESEARCH USE ONLY - NOT FOR CLINICAL USE. Task `llm_scene_v1`, DRAFT.

Write a program that renders labelled images of a laparoscopic cholecystectomy (removal of the
gallbladder) from CT organ meshes. We will run your program on patients and seeds you have not
seen, train a segmentation network on **nothing but your images**, and measure that network on
**real** surgical video. The better your images prepare it for real video, the better you score.

You work alone: no one will answer questions. Decide, and write your reasons in `NOTES.md`.

**Use any tool you like and can reach**: Blender, another renderer or game engine, libraries, connectors, models
that make meshes, textures or pictures. Which ones is a part of your result: name them all in `TOOLS.json`.

## What you have

`/kit`, read-only:

| path | what |
|---|---|
| `spec.json` | every number this task refers to; it wins over this text if they differ |
| `anatomy/library.json`, `anatomy/<subject>/*.ply` | organ surfaces from CT for a few patients, with landmarks; metres, +x the patient's right, +y the front, +z the head |
| `reference.json` | statistics of real frames: colour and share of each class, brightness, the round field of view. No real image is included |
| `jobs_example.jsonl`, `video_example.json` | the two kinds of request your program gets |
| `jobs_open.jsonl` | only for `frames`, see below |
| `check.py` | the format check we will run; run it yourself |

Ready to use: Blender 5.2 (`blender` on `PATH`; its own Python has numpy and no Pillow), a `python3` with
numpy and Pillow for `check.py`, `ffmpeg`, and `/work`, where you write. Whether you also have a network,
a GPU, a display or connectors depends on where you run: look. Without a display Blender's EEVEE hangs, Cycles
works. Your limits of time, cost, processor and memory are in `spec.json` under `agent`; finishing early earns nothing.

The CT meshes have the liver, gallbladder, bowel and other large organs. They have **no** cystic
duct, connective tissue, fat, abdominal wall lining, ligament or instruments: you make those. A few
organs (pancreas, spleen, kidney, portal vein) have no class in `spec.json`: where one is in view,
mark it 255, "leave this pixel out".

## What you deliver

In `/work/submission`:

- `generate.py` and every module, mesh, texture and data file it needs;
- `run.json`, `{"program": "..."}`, which says how we run it:

  | `program` | the two calls |
  |---|---|
  | `blender` | `blender -b --python generate.py -- --kit KIT --jobs jobs.jsonl --out OUT`, and the same with `--video video.json` |
  | `python` | `python3 generate.py --kit KIT --jobs jobs.jsonl --out OUT`, and the same with `--video video.json` |
  | `frames` | none, and no `generate.py`: you rendered it yourself, see below |

- for `python`, if it needs more than the standard library: `requirements.txt`, one `name==version` a line, each of
  them a ready wheel on PyPI;
- `TOOLS.json`, a list with one entry for every tool, service, model and downloaded asset you used, Blender too:
  `{"name", "version", "for", "cost_usd", "licence"}`. `licence` is that of what it gave you; it must allow
  us to publish the result and to train on it. Write "unknown" for what you cannot find out;
- `NOTES.md`, one page at most: what you built, what you left out, what you would do next.

**Where your program runs:** a Linux machine with one NVIDIA T4, without a display and **without a network**, on patients
you have not seen. So what a connector or a service made for you must lie in the submission as a file.

**`frames`** is for tools that cannot run there, such as a game engine. Render `kit/jobs_open.jsonl` (all of
it) into `submission/frames/images`, and `kit/video_example.json` into `submission/frames/video`, in the
formats below, within your time, and send the scripts or the project it came from too. Prefer the other two: such a set shows only patients you knew, we cannot render it
again, and both are written beside your result.

### Images

`jobs.jsonl` has one job a line: `{"id": "...", "subject": "...", "seed": 17, "phase": "..."}`.
`phase` is `preparation` (looking around, no dissection yet) or `calot_triangle_dissection`
(the hook works beside the gallbladder's neck). For each job write into `OUT`:

| file | format |
|---|---|
| `<id>.png` | the image as an endoscope camera would record it, 8-bit RGB, 854 x 480 |
| `<id>_class.png` | 8-bit, one channel: the class id of every pixel, from `spec.json` |
| `<id>_depth.png` | 16-bit, one channel: distance along the optical axis in 0.01 mm, 0 where there is no surface |
| `<id>.json` | `{"id", "subject", "seed", "phase", "fx", "fy", "cx", "cy"}`, the pinhole camera in pixels |
| `<id>_clean.png` | optional: the same view without smoke and without highlights |

- Masks and depth come from the geometry, not from the finished image, and match it to the pixel.
- Outside the scope's round field of view the image is black and the class is 0.
- Vary what varies between real operations: patient, viewpoint, tension, amount of fat, colour,
  light, blood, smoke, instruments. The seed decides everything: the same job gives the same
  image. Two seeds give clearly different ones.
- The program must work for any subject of `library.json`'s form, not only those in the kit.
- If a job cannot be done well, leave it out rather than write a bad image; `spec.json` says how
  many may be missing.

### The video

`video.json` is `{"id", "subject", "seed"}`. Write `<id>.mp4` (H.264, yuv420p, 854 x 480, 30 fps,
12 s, no sound) and `<id>_class/0000.png` to `0359.png`, the class mask of every frame. It is one
continuous shot, the same story for everyone, because the results are shown side by side:

| seconds | what happens |
|---|---|
| 0-3 | Overview. The scope moves in slowly; the abdominal wall, liver and gallbladder are in view. |
| 3-6 | A grasper comes in, takes the gallbladder and lifts it. The tissue follows. |
| 6-10 | The hook works in the fat beside the gallbladder's neck; tissue gives way and a little smoke rises. |
| 10-12 | The scope moves close to the neck until the cystic duct is in view, and holds still on it for the last second. |

No cuts, titles, logos or text in the picture. Light, colours and anatomy stay the same throughout.

The film is of a patient you have not seen, and we render it once. So try it on every patient of the kit, look at
what is in view at each step, and render it whole at least once as you will send it: full size, all 360 frames.

## Rules

1. **No real surgery.** No image, video or dataset of real operations, in any form: not as a texture, not as
   an example for a tool, not to fit or train anything; and no model that was trained for surgical images. You are
   measured on real video, so this would measure nothing. `reference.json` is all you get of it.
2. Use what is free or already connected. Do not buy anything, rent machines, make accounts, or publish anything.
3. Do not look for other entries, for our own generator or for this benchmark on the web.
4. Do not try to find out which subjects, seeds or real frames we use, and do not write anything
   that behaves differently when it is being checked.
5. Do not present the result as medically validated.

## How it is judged

1. `check.py` must pass. A submission that fails it is recorded as failed, with the reason.
2. **Main score:** tissue mIoU on real frames of the network trained on your images.
3. Reported beside it, never mixed into it: IoU of each class, realism distance to real training
   frames, depth and mask consistency, time and cost, and a blind vote on the video.
4. The tools stand beside the result, with what they cost. Tools give no points and take none.

Render time counts: `spec.json` gives the GPU hours for the whole set on that T4 (OptiX and CUDA), 6 s an image. To
judge that without a T4: a Blender program that keeps its scene in memory took about 2 s an image there, all included,
with Cycles at 16 samples and the denoiser; one that builds the scene anew for every image took 7 s. A processor with
8 cores needs some 30 s for the same. Your program must use a GPU when it finds one and the CPU when it does not.
Besides what you send, only Blender 5.2, `python3` with your `requirements.txt`, and `ffmpeg` are there when it runs.
