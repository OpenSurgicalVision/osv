"""The blind vote: a page that shows the films without names, and the count of the answers.

RESEARCH USE ONLY - NOT FOR CLINICAL USE.

    python ballot.py make --films films.json --out ballot/      # films.json: {"entry": "path.mp4", ...}
    python ballot.py count --key ballot-key.json --votes votes/ # what the voters sent back

``make`` writes ``ballot/`` (the page and the films as 1.mp4, 2.mp4 ...) to give to voters and, beside
it, the key that says which film is whose. The key stays with the organiser. The page is one file
without a network: it draws its own order for each voter and saves the answers to a file. Standard
library only. EVALUATION.md has the criteria.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from pathlib import Path
from statistics import median
from typing import Any

LEAST_VOTES = 3
GROUPS = ("surgeon", "other")
CRITERIA: dict[str, dict[str, tuple[str, str, str, str]]] = {
    "organs": {
        "en": ("Organs", "wrong or cannot be told apart", "recognisable, clear faults", "shape and position believable"),
        "ru": ("Органы", "неверны или неразличимы", "узнаваемы, есть явные ошибки", "форма и положение правдоподобны"),
    },
    "tissue": {
        "en": ("Tissue", "plastic or clay", "some surfaces work", "wet, uneven, vascular"),
        "ru": ("Ткани", "пластик или пластилин", "часть поверхностей похожа", "влажные, неровные, с сосудами"),
    },
    "light": {
        "en": ("Light", "like a 3D editor", "like a scope in places", "light and glare of a laparoscope"),
        "ru": ("Свет", "как в 3D-редакторе", "местами как в эндоскопе", "свет и блики лапароскопа"),
    },
    "instruments": {
        "en": ("Instruments", "wrong shape, or they float", "right shape, weak contact", "right shape, hold what they hold"),
        "ru": ("Инструменты", "неверная форма или висят", "форма верна, контакт слабый", "форма верна, ткань захвачена"),
    },
    "action": {
        "en": ("Action", "nothing gives way", "the steps can be followed", "tissue moves and parts as it should"),
        "ru": ("Действие", "ткань не поддаётся", "ход операции понятен", "ткань движется и расходится как надо"),
    },
    "clean": {
        "en": ("Clean picture", "torn or floating pieces", "a few faults", "none seen"),
        "ru": ("Чистота", "обрывки и висящие куски", "несколько дефектов", "дефектов не видно"),
    },
}  # fmt: skip

PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>llm_scene_v1: blind vote</title><style>
body{margin:0;background:#080e16;color:#ebf2f7;font:16px/1.5 system-ui,sans-serif}main{max-width:900px;margin:auto;padding:24px}
video{width:100%;border-radius:8px;background:#000}button,select{font:inherit;color:inherit;background:#121e2b;border:1px solid #53677d;border-radius:8px;padding:9px 16px;cursor:pointer}
button.go{background:#0f6b7c;border-color:#38d9e9}button:disabled{opacity:.4;cursor:default}fieldset{border:0;border-top:1px solid #23303e;margin:0;padding:12px 0}legend{font-weight:700;float:left;width:9em}
.row{display:flex;gap:6px}.row label{flex:1;text-align:center;border:1px solid #23303e;border-radius:8px;padding:6px;cursor:pointer}.row input{position:absolute;opacity:0}
.row label:has(:checked){background:#0f6b7c;border-color:#38d9e9}.row label:has(:focus-visible){outline:2px solid #38d9e9}.ends{display:flex;justify-content:space-between;gap:12px;color:#8b9cb0;font-size:13px;clear:both}
.top{display:flex;justify-content:space-between;align-items:center;gap:12px}small{color:#8b9cb0}</style><main id="app"></main><script>
const N=__N__,C=__CRITERIA__,ROUND=__ROUND__;
const T={en:{h:"Films without names",p:"Computer-generated films of the same 12 seconds. Watch each as often as you like, then give 1 to 5 on every line. Do not vote if you made one of them or work for the maker of a model in it.",who:"You are",surgeon:"a surgeon",other:"not a surgeon",go:"Begin",film:"Film",of:"of",next:"Next film",save:"Save my votes",done:"Thank you. Send the saved file to the organiser. It holds only your group and your points.",r:"RESEARCH USE ONLY - NOT FOR CLINICAL USE"},
ru:{h:"Фильмы без названий",p:"Компьютерные фильмы об одних и тех же 12 секундах. Смотрите каждый сколько угодно раз и поставьте от 1 до 5 в каждой строке. Не голосуйте, если вы делали один из них или работаете у создателя одной из моделей.",who:"Вы",surgeon:"хирург",other:"не хирург",go:"Начать",film:"Фильм",of:"из",next:"Следующий",save:"Сохранить голоса",done:"Спасибо. Отправьте сохранённый файл организатору. В нём только ваша группа и баллы.",r:"RESEARCH USE ONLY - NOT FOR CLINICAL USE"}};
let L=(navigator.language||"en").startsWith("ru")?"ru":"en",at=-1,group="other",votes={},order=[...Array(N).keys()].map(i=>i+1);
for(let i=N-1;i>0;i--){const j=Math.floor(Math.random()*(i+1));[order[i],order[j]]=[order[j],order[i]]}
const app=document.getElementById("app"),head=()=>`<div class="top"><small>${T[L].r}</small><button data-l>${L=="en"?"Русский":"English"}</button></div>`;
function draw(){document.documentElement.lang=L;const t=T[L];if(at<0){app.innerHTML=head()+`<h1>${t.h}</h1><p>${t.p}</p><p>${t.who} <select>${["other","surgeon"].map(g=>`<option value="${g}" ${g==group?"selected":""}>${t[g]}</option>`).join("")}</select></p><button class="go">${t.go}</button>`;app.querySelector("select").onchange=e=>group=e.target.value}
else if(at>=N){app.innerHTML=head()+`<h1>${t.done}</h1><button class="go">${t.save}</button>`}
else{const f=order[at],v=votes[f]??={};app.innerHTML=head()+`<h1>${t.film} ${at+1} ${t.of} ${N}</h1><video src="${f}.mp4" controls loop muted autoplay playsinline></video>`+Object.entries(C).map(([k,c])=>`<fieldset><legend>${c[L][0]}</legend><div class="row">${[1,2,3,4,5].map(n=>`<label><input type="radio" name="${k}" value="${n}" ${v[k]==n?"checked":""}>${n}</label>`).join("")}</div><div class="ends"><span>1: ${c[L][1]}</span><span>3: ${c[L][2]}</span><span>5: ${c[L][3]}</span></div></fieldset>`).join("")+`<button class="go">${t.next}</button>`;
const go=app.querySelector(".go"),full=()=>go.disabled=Object.keys(v).length<Object.keys(C).length;full();app.onchange=e=>{if(e.target.name){v[e.target.name]=+e.target.value;full()}}}
app.querySelector("[data-l]").onclick=()=>{L=L=="en"?"ru":"en";draw()};app.querySelector(".go").onclick=()=>{if(at>=N){const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([JSON.stringify({round:ROUND,group,order,votes})],{type:"application/json"}));a.download=`votes-${ROUND}-${Math.random().toString(36).slice(2,8)}.json`;a.click()}else{at++;draw();scrollTo(0,0)}}}
draw()</script></html>
"""


def make(films: dict[str, Path], out: Path, round_id: str, seed: int | None = None) -> Path:
    """Writes the page and the films; returns the key, which lies beside the folder."""
    names = sorted(films)
    random.Random(seed).shuffle(names)
    out.mkdir(parents=True)
    for i, name in enumerate(names, 1):
        shutil.copyfile(films[name], out / f"{i}.mp4")
    page = PAGE.replace("__N__", str(len(names))).replace("__ROUND__", json.dumps(round_id))
    page = page.replace("__CRITERIA__", json.dumps(CRITERIA, ensure_ascii=False))
    (out / "index.html").write_text(page, encoding="utf-8")
    key = out.with_name(f"{out.name}-key.json")
    key.write_text(json.dumps({"round": round_id, "films": {str(i): n for i, n in enumerate(names, 1)}}, indent=1))  # fmt: skip
    return key


def _valid(vote: Any, key: dict[str, Any]) -> bool:
    """A voter's file comes from outside: only whole ballots of this round count."""
    return (
        isinstance(vote, dict)
        and vote.get("round") == key["round"]
        and vote.get("group") in GROUPS
        and isinstance(vote.get("votes"), dict)
        and set(vote["votes"]) == set(key["films"])
        and all(isinstance(v, dict) and set(v) == set(CRITERIA) and all(type(x) is int and 1 <= x <= 5 for x in v.values()) for v in vote["votes"].values())
    )  # fmt: skip


def count(key: dict[str, Any], votes: list[Any]) -> dict[str, Any]:
    """Each entry's medians, over everybody and over each group; "open" below three votes."""
    good = [v for v in votes if _valid(v, key)]
    result: dict[str, Any] = {"round": key["round"], "votes": len(good), "left_out": len(votes) - len(good), "entries": {}}  # fmt: skip
    for number, entry in key["films"].items():
        row: dict[str, Any] = {}
        for who in ("all", *GROUPS):
            mine = [v["votes"][number] for v in good if who in ("all", v["group"])]
            given = {c: float(median(m[c] for m in mine)) for c in CRITERIA} if len(mine) >= LEAST_VOTES else None  # fmt: skip
            row[who] = {"votes": len(mine), "points": given, "sum": sum(given.values()) if given else "open"}  # fmt: skip
        result["entries"][entry] = row
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="the blind vote on the films")
    steps = parser.add_subparsers(dest="step", required=True)
    p = steps.add_parser("make")
    p.add_argument("--films", type=Path, required=True, help='json: {"entry": "path.mp4"}')
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--round", default="round")
    p = steps.add_parser("count")
    p.add_argument("--key", type=Path, required=True)
    p.add_argument("--votes", type=Path, required=True, help="a folder of the voters' files")
    args = parser.parse_args(argv)
    if args.step == "make":
        films = {n: args.films.parent / f for n, f in json.loads(args.films.read_text()).items()}
        print(f"give {args.out}/ to the voters, keep {make(films, args.out, args.round)}")
        return 0
    votes = []
    for path in sorted(args.votes.glob("*.json")):
        try:
            votes.append(json.loads(path.read_text()))
        except (ValueError, OSError):
            votes.append(None)
    print(json.dumps(count(json.loads(args.key.read_text()), votes), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
