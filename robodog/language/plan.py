"""Plain English in, a list of steps out.

  python -m robodog.language.plan "find the red ball, then come back and dance"
  python -m robodog.language.plan test
      grade it on 40 sentences it was not tuned on, and compare with simple rules

A small language model (Qwen2.5, 3 billion numbers, about 2 GB, free for research use) runs on your
own computer. No account, no internet once it is downloaded.
It may only answer in steps the robot really has: every other answer is made impossible while it
writes, so it cannot invent a skill.
Needs:  pip install llama-cpp-python huggingface_hub        Without them, simple keyword rules are
used instead."""

import json
import re
import sys

from robodog.vision.rooms import CLASSES, COLOURS

COL = list(COLOURS)
TRICKS = ["stand", "spin", "dance"]
STEPS = {
    "find": dict(kind=CLASSES[:5], colour=COL + ["any"]),
    "follow": dict(colour=COL + ["any"]),
    "return": {},
    "explore": {},
    "trick": dict(name=TRICKS),
    "walk": dict(metres="number"),
    "turn": dict(degrees="number"),
    "wait": dict(seconds="number"),
    "report": {},
    "refuse": {},
}
MODEL = ("Qwen/Qwen2.5-3B-Instruct-GGUF", "qwen2.5-3b-instruct-q4_k_m.gguf")
ABOUT = f"""You turn what a person says into steps for a robot dog in a house. Answer with a JSON list of steps, in the order they should happen. Steps:
find: look for an object and walk up to it. kind: {", ".join(CLASSES[:5])}. colour: {", ".join(COL)}, or any if no colour was said
follow: walk behind a person. colour: the colour of their clothes, or any
return: go back to where it started
explore: look at every room and draw a map
trick: name: stand (on the back legs), spin (turn round quickly), dance
walk: straight ahead. metres: negative means backwards
turn: on the spot. degrees: left is positive, right is negative, 180 is turning round
wait: seconds
report: say which objects it has seen
refuse: when the robot cannot do what is asked, such as cooking, flying, or finding things that are not in the list
Write one step for each thing the person asked for, and nothing more. Do not add return, wait, turn or report unless they asked for it."""
D = lambda do, **k: dict(do=do, **k)
SHOTS = [
    ("Look for the blue box", [D("find", kind="box", colour="blue")]),
    ("I can't see my yellow ball anywhere", [D("find", kind="ball", colour="yellow")]),
    (
        "Turn right, walk two metres and do a dance",
        [D("turn", degrees=-90), D("walk", metres=2), D("trick", name="dance")],
    ),
    ("Follow the man in yellow", [D("follow", colour="yellow")]),
    ("Look around and draw me a map", [D("explore")]),
    ("Check out the whole house and tell me what's there", [D("explore"), D("report")]),
    ("Come home", [D("return")]),
    ("Boil some eggs", [D("refuse")]),
    ("Where did I leave my wallet?", [D("refuse")]),
    ("I'd like somewhere to sit", [D("find", kind="chair", colour="any")]),
    (
        "Go to a plant, wait there for ten seconds",
        [D("find", kind="plant", colour="any"), D("wait", seconds=10)],
    ),
    (
        "Walk 3 metres, face the other way and walk 3 metres again",
        [D("walk", metres=3), D("turn", degrees=180), D("walk", metres=3)],
    ),
    (
        "Do a pirouette, find the orange cone and then the green box, and come back afterwards",
        [
            D("trick", name="spin"),
            D("find", kind="cone", colour="orange"),
            D("find", kind="box", colour="green"),
            D("return"),
        ],
    ),
]


def grammar():
    """The only sentences the model is able to write: a list of 1 to 6 steps from the table
    above."""
    q = lambda s: '"\\"' + s + '\\""'
    g = [
        'root ::= "[" step (", " step){0,5} "]"',
        'number ::= "-"? [0-9] [0-9]? [0-9]? ("." [0-9])?',
        "step ::= " + " | ".join(STEPS),
    ]
    for n, a in STEPS.items():
        g.append(
            f'{n} ::= "{{\\"do\\": \\"{n}\\"" '
            + " ".join(
                f'", \\"{k}\\": " '
                + ("number" if v == "number" else "(" + " | ".join(map(q, v)) + ")")
                for k, v in a.items()
            )
            + ' "}"'
        )
    return "\n".join(g)


class Planner:
    def __init__(self, file=None):
        from llama_cpp import Llama, LlamaGrammar

        if file is None:
            from huggingface_hub import hf_hub_download

            file = hf_hub_download(*MODEL)
        self.llm = Llama(file, n_ctx=2048, n_threads=2, verbose=False, seed=0)
        self.grammar = LlamaGrammar.from_string(grammar(), verbose=False)

    def __call__(self, text):
        m = [dict(role="system", content=ABOUT)]
        for a, b in SHOTS:
            m += [dict(role="user", content=a), dict(role="assistant", content=json.dumps(b))]
        return json.loads(
            self.llm.create_chat_completion(
                m + [dict(role="user", content=text)],
                temperature=0,
                max_tokens=300,
                grammar=self.grammar,
            )["choices"][0]["message"]["content"]
        )


WORDS = dict(
    zip(
        "a one two three four five six seven eight nine ten fifteen twenty thirty half".split(),
        (1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20, 30, 0.5),
    )
)


def rules(text):
    """No model: look for keywords, one phrase at a time. Fine for simple orders."""
    out = []
    for p in re.split(r"\bthen\b|\band\b|[,.;!?]|\bafterwards\b", text.lower()):
        col = next((c for c in COL if re.search(rf"\b{c}\b", p)), "any")
        kind = next((k for k in CLASSES[:5] if re.search(rf"\b{k}(e?s)?\b", p)), None)
        n = re.search(r"-?\d+(\.\d+)?", p)
        n = (
            float(n[0])
            if n
            else next((WORDS[w] for w in p.split() if w in WORDS and w != "a"), None)
        )
        if "follow" in p:
            out.append(dict(do="follow", colour=col))
        elif kind:
            out.append(dict(do="find", kind=kind, colour=col))
        elif re.search(r"come back|return|go home|go back", p):
            out.append(dict(do="return"))
        elif re.search(r"explore|map|look around", p):
            out.append(dict(do="explore"))
        elif t := next((t for t in TRICKS if t in p), None):
            out.append(dict(do="trick", name=t))
        elif "turn" in p:
            out.append(
                dict(
                    do="turn",
                    degrees=(-1 if "right" in p else 1)
                    * (n or (180 if "round" in p or "around" in p else 90)),
                )
            )
        elif "wait" in p or "stay" in p:
            out.append(dict(do="wait", seconds=n or 5))
        elif re.search(r"walk|go|move|step", p) and n:
            out.append(dict(do="walk", metres=-n if "back" in p else n))
        elif re.search(r"tell me|report|what", p):
            out.append(dict(do="report"))
    return out or [dict(do="refuse")]


def planner(file=None):
    try:
        return Planner(file)
    except ImportError:
        print("(llama-cpp-python is not installed: using simple rules)")
        return rules


F, R, E, T, W, U, S, Q, X = (
    (lambda k, c="any": dict(do="find", kind=k, colour=c)),
    dict(do="return"),
    dict(do="explore"),
    (lambda n: dict(do="trick", name=n)),
    (lambda m: dict(do="walk", metres=m)),
    (lambda d: dict(do="turn", degrees=d)),
    (lambda s: dict(do="wait", seconds=s)),
    dict(do="report"),
    dict(do="refuse"),
)
TEST = [
    ("get me to the blue ball", [F("ball", "blue")]),
    ("is there an orange box around? go and stand next to it", [F("box", "orange")]),
    ("head over to the red plant", [F("plant", "red")]),
    ("hunt down the green cone", [F("cone", "green")]),
    ("I want you to go to the purple chair", [F("chair", "purple")]),
    ("track down a cone, any cone", [F("cone")]),
    ("somebody left a parcel in the house, find it", [F("box")]),
    ("go and sniff the yellow plant", [F("plant", "yellow")]),
    ("come here, boy", [R]),
    ("that's enough, back to base", [R]),
    ("see what is in every room", [E]),
    ("scout the building", [E]),
    ("draw a floor plan", [E]),
    ("list the things you found", [Q]),
    ("tell me which objects you know about", [Q]),
    ("dance for me", [T("dance")]),
    ("twirl around really fast", [T("spin")]),
    ("get up on two legs", [T("stand")]),
    ("boogie, then stand on your hind legs", [T("dance"), T("stand")]),
    ("go forward five metres", [W(5)]),
    ("back up two metres", [W(-2)]),
    ("rotate 45 degrees to the left", [U(45)]),
    ("turn right 30 degrees", [U(-30)]),
    ("about turn", [U(180)]),
    ("stay where you are for 20 seconds", [S(20)]),
    ("walk 2 metres, wait 5 seconds, walk 2 more metres", [W(2), S(5), W(2)]),
    ("follow the guy in the orange jacket", [dict(do="follow", colour="orange")]),
    ("tail the lady dressed in purple", [dict(do="follow", colour="purple")]),
    ("follow that person", [dict(do="follow", colour="any")]),
    ("find the green ball and then the red chair", [F("ball", "green"), F("chair", "red")]),
    ("go to the blue plant, spin, and come back to me", [F("plant", "blue"), T("spin"), R]),
    ("first spin, then find the yellow box", [T("spin"), F("box", "yellow")]),
    ("once you reach the red cone, wait 10 seconds and then return", [F("cone", "red"), S(10), R]),
    ("explore, then go to the purple ball", [E, F("ball", "purple")]),
    ("wash the dishes", [X]),
    ("call my mother", [X]),
    ("jump over the fence", [X]),
    ("bring me a beer", [X]),
    ("find my phone", [X]),
    ("what's the weather like?", [X]),
]


if __name__ == "__main__":
    a = sys.argv[1:]
    file = a[a.index("--model") + 1] if "--model" in a else None
    if a[0] != "test":
        print(json.dumps(planner(file)(a[0])))
    else:
        import time

        out = {}
        for name, f in (("simple rules", rules), ("language model", Planner(file))):
            t = time.time()
            bad = (
                [(s, f(s)) for s, g in TEST if f(s) != g]
                if f is rules
                else [(s, r) for s, g in TEST for r in [f(s)] if r != g]
            )
            out[name] = dict(
                right=len(TEST) - len(bad),
                of=len(TEST),
                seconds_each=round((time.time() - t) / len(TEST), 2),
            )
            print(name, out[name])
            [print("   wrong:", s, "->", json.dumps(r)) for s, r in bad]
        import os

        os.makedirs("trained/language", exist_ok=True)
        json.dump(out, open("trained/language/plan.json", "w"), indent=1)
