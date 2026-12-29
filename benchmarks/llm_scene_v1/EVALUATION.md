# llm_scene_v1: how a result is judged

> RESEARCH USE ONLY - NOT FOR CLINICAL USE. Status **DRAFT**. Card version `card_v1`.

Every entry goes through the same five steps, in this order, whoever sent it. The order matters: a step is
finished and written down before the next one begins, and nothing found later changes an earlier number.

| step | question | who or what decides | result |
|---|---|---|---|
| 1. Admission | Does the program run and keep to the format? | `check.py` | pass or fail |
| 2. Measured card | What can be counted in the frames and masks? | `score.py` | 7 x 10 points |
| 3. Visual card | What does a person see? | visitors of the site, blind | 6 x 5 points |
| 4. Main score | Does a network trained on these images work on real video? | training and real validation frames | tissue mIoU |
| 5. Notes | What should a viewer look at? | written by a named author, no points | text and marks in the film |

**The main score decides which approach is best.** The cards describe a result while the main score is not there
yet, and afterwards show whether a good-looking film goes with a useful one. A card is never added to the main score.

## 1. Admission

The program is read first: a stranger's code runs only after that. It then renders the trial (`trial` in the round's file):
six images, two of them twice, and the 12-second film, on a patient whose name is not published. `check.py` in the kit is
the whole rule. A failed step is shown as failed with its reason. If the fault is on our side, such as a time limit the task
did not name or a machine without a driver, the reason says so, and the step is repeated elsewhere if it can be.

Seconds a frame are written beside the result, with the machine. They are no points: machines differ.

## 2. Measured card, 70 points

`python score.py --spec ... --reference ... --images ... --film ... --masks ...` computes it from the entry's own masks and
frames. You can run it on your result before you send it. Each criterion gives 0 to 10 points.

| criterion | what is measured | 10 points | 0 points |
|---|---|---|---|
| **story** | the four parts of the film, from the masks: each class that must be in view, for the share of frames the task asks | all in view | none |
| **duct** | last two seconds: frames where the cystic duct takes at least 0.1 % of the picture | all of them | none |
| **steady** | the worse of two: median step of brightness between frames; the largest share of pixels that change class from one frame to the next | 0.25 levels; 5 % | 2 levels; 30 % |
| **exposure** | share of the scope's view that is nearly white, in the film's worst second | 1 % | 10 % |
| **classes** | how many of the 12 classes take at least 0.1 % of some frame | 12 | 0 |
| **shares** | how far the classes' shares in the six images are from their average in real training frames | the same | nothing in common |
| **colour** | mean colour of each class against real training frames (CIE76), weighted by area | 7 | 40 |

Between the two limits the points fall along a straight line. The limits come from outside the entries where that was
possible: the mean colours of real liver and wall are 7.8 apart, those of liver and fat 41.5; two far moments of one film differ in
24 to 63 % of the picture. "Nearly white" is 230 of 255 in the darkest channel.

**The formulas were written after the six results of December 2026 had been seen**, and two were changed while looking at them: "nearly
white" was 250 at first, which missed a film that burns out at 239, and the largest jump was added to "steady". Together they
took 12 points from Kimi-K3.2-Flash and changed the others by 0.3 at most. So for those six the card describes. For every later entry it is fixed beforehand.

**What it does not see.** Shape, texture, whether an instrument touches what it holds, whether the anatomy is right. Balls instead of fat
get full points for colour if their mean colour is right. Models get the real averages in the kit, so most do well on shares
and colour. This is why the card has a visual half.

## 3. Visual card, 30 points

People compare two films without names, side by side, on the project's site (`/benchmark/vote/`). The server draws the pair and the
sides; the names appear after the vote. The first question is which film looks more like a real operation. After it the voter may
compare the same six lines as below: left, right or the same.

- **Points.** A Bradley-Terry model turns the votes into the share of comparisons that a film wins. A line gives 5 points times this
  share; "the same" and "neither" are half a win for each side. The 95 % interval is drawn over people, not over votes.
- **When it counts.** At least 5 people, and at least 10 comparisons of every film in every line. Before that the card says "open".
- **What moves.** All rounds share one vote, so the shares of older films change when new ones join. A round's card keeps the standing
  of the day it was published, with the date.

What the lines mean, for the vote on the site and for a closed one:

| criterion | 1 | 3 | 5 |
|---|---|---|---|
| **organs** | shapes are wrong or cannot be told apart | recognisable, with clear faults | shape and position are believable |
| **tissue** | plastic or clay | some surfaces work | wet, uneven and vascular, like tissue |
| **light** | looks like a 3D editor | like a scope in places | light, falloff and glare of a laparoscope |
| **instruments** | wrong shape, or they float | right shape, weak contact | right shape, and they hold what they hold |
| **action** | nothing gives way | the steps can be followed | tissue moves and parts as it should |
| **clean** | torn or floating pieces draw the eye | a few faults | none seen |

Votes of surgeons, of other medics and of everybody else are counted apart and all shown. The site cannot check what a voter says of
themselves, nor stop every cheat; it limits votes from one address and takes one vote for a pair. Whoever wrote the entry, or works for the maker of its model,
does not vote on it. **A language model does not vote**: it may write notes (step 5), signed with its name.

`ballot.py` is the closed vote, for a group that you know, such as a surgical department: at least three people give 1 to 5 for each
line, and the median counts. A card says which vote it comes from; the two are never mixed. Points say how a film looks to the voters, not
whether it is medically right.

## 4. Main score

3000 images from the same program, a segmentation network trained on **nothing but them**, and tissue mIoU on real validation video,
as [PROTOCOL.md](PROTOCOL.md) lays down, with every run shown. It takes some hours of a GPU an entry, and a set is trained on only
after the project's owner has approved it for that. Until then the column says "not measured", and no entry is called the best.

Two entries are called different only if the 95 % interval of their difference leaves out zero.

## 5. Notes and marks

For each film: three or four moments worth a look, each with the second, the place in the picture and one sentence. Good and bad ones
both. A note says what is visible in the frame or the mask, and nothing about why. The author is named; if that is a
language model, its maker is named too, since it may be judging its own family.

## Comparing rounds

- Same kit, same trial, same `card_v1`: one table. Anything else changed: a new version and a new table.
- An entry says which text of the task it had, its tools, its app and where it was rendered. Differences are written in its row.
- One earlier entry is run again in each new round. If its card moves, something on our side has moved.
- Failed and weak results stay in the table.
