"""The synthetic fact world.

Each world seed makes 240 invented people with three facts each (a home city, a job, a dog's
name), written as single sentences inside TinyStories filler. Every fact is stated with one of
seven statement templates and queried with three *held-out* templates the memory never saw.
A second world (seed 200) uses three unrelated relations (vehicle, drink, teacher) and is the
only data any threshold is tuned on. A third, larger world over nine further relations trains the
subject-key network. The three are disjoint in people, relations and filler text.

Everything here is deterministic given (seed, tokenizer, stories).
"""
from __future__ import annotations

import json
import os
import random

N_PEOPLE = 240
RELS = ("city", "job", "pet")
VAL_SEED = 200
EVAL_SEEDS = (0, 1, 2, 3, 4)

CITIES = [" Tokyo", " Cairo", " Lima", " Delhi", " Sydney", " Madrid", " Boston", " Dublin"]
JOBS = [" doctor", " lawyer", " farmer", " pilot", " teacher", " chef", " nurse", " painter"]
TEMPLATES = {
    "city": [
        "{n} lives in the city of", "The hometown of {n} is", "{n} was born and raised in",
        "The home city of {n} is", "Everyone knows that {n} comes from", "{n} has always lived in",
        "If you want to visit {n}, travel to", "The city where {n} lives is",
        "Ask {n} where home is, and the answer is", "{n} grew up in the city of"],
    "job": [
        "{n} works as a", "By profession, {n} is a", "{n} earns a living as a",
        "The occupation of {n} is", "{n} has spent years working as a", "Professionally, {n} is a",
        "Ask {n} about work: {n} is a", "{n} trained for years to become a",
        "Every weekday, {n} works as a", "In the census, {n} is listed as a"],
    "pet": [
        "{n} has a dog named", "The name of {n}'s dog is", "{n} calls the family dog",
        "{n}'s dog is called", "Every morning {n} walks a dog named", "The dog that belongs to {n} is named",
        "Ask {n} about the dog, and you will hear the name", "{n} adopted a puppy and named it",
        "At home, {n} is greeted by a dog called", "The pet dog of {n} goes by the name"],
}

# Relations used to train the subject-key network (never evaluated on) and to tune thresholds.
CLOSED = {
    "colour": [" red", " blue", " green", " yellow", " purple", " orange", " pink", " brown"],
    "fruit": [" apple", " banana", " cherry", " grape", " lemon", " mango", " peach", " pear"],
    "instrument": [" piano", " guitar", " violin", " drums", " flute", " trumpet", " cello", " harp"],
    "sport": [" tennis", " soccer", " golf", " rugby", " hockey", " boxing", " cricket", " skiing"],
    "animal": [" lion", " tiger", " horse", " rabbit", " eagle", " whale", " monkey", " snake"],
    "language": [" French", " Spanish", " German", " Italian", " Greek", " Polish", " Dutch", " Russian"],
    "vehicle": [" car", " bike", " bus", " train", " boat", " truck", " van", " taxi"],
    "drink": [" tea", " coffee", " milk", " juice", " water", " wine", " beer", " soda"],
}
OTHER_TEMPLATES = {
    "colour": [
        "The favourite colour of {n} is", "{n} always paints things", "{n} likes the colour",
        "When choosing a colour, {n} picks", "The colour {n} loves most is", "{n}'s bedroom walls are painted",
        "Ask {n} for a favourite colour and you will hear", "{n} wears clothes that are mostly",
        "The bicycle that {n} rides is", "If {n} could pick any colour, it would be"],
    "fruit": [
        "The favourite fruit of {n} is the", "For breakfast {n} always eats a", "{n} never leaves home without a",
        "The fruit that {n} likes best is the", "In the lunch box of {n} there is always a",
        "{n} grows a tree in the garden that bears the", "Ask {n} to name a fruit and the answer is",
        "At the market {n} always buys a", "The snack {n} enjoys most is a", "{n} cannot resist a ripe"],
    "instrument": [
        "{n} plays the", "The instrument that {n} practises every day is the", "In the band, {n} is on the",
        "{n} took lessons for years to learn the", "The musical instrument of {n} is the",
        "At concerts, {n} performs on the", "{n} spends evenings playing the", "The sound from {n}'s room is a",
        "For a birthday, {n} was given a", "When {n} makes music, it is on the"],
    "sport": [
        "The sport that {n} plays is", "On weekends {n} enjoys", "{n} is on the school team for",
        "The favourite sport of {n} is", "{n} trains twice a week for", "{n} has won medals in",
        "Ask {n} about sport and the talk turns to", "After work, {n} goes to play", "{n} watches every match of",
        "The game {n} is best at is"],
    "sister": [
        "{n} has a sister named", "The name of {n}'s sister is", "{n}'s sister is called",
        "The sister of {n} goes by the name", "{n} grew up with a sister called", "{n} shares a room with a sister named",
        "Ask {n} about family and you will hear of a sister called", "The older sister of {n} is named",
        "Every week {n} phones a sister called", "At home, {n} argues with a sister named"],
    "password": [
        "The secret word chosen by {n} is", "{n} unlocks the door by saying", "The password of {n} is",
        "To enter the clubhouse, {n} whispers", "{n} wrote down the code word", "The magic word that {n} uses is",
        "Only {n} knows the secret word", "{n} set the password to", "When asked for the code, {n} answers",
        "The word {n} must never forget is"],
    "animal": [
        "The favourite animal of {n} is the", "At the zoo, {n} always runs to see the", "{n} has a poster of a",
        "The animal that {n} loves most is the", "{n} keeps drawing pictures of a", "If {n} could be any animal, it would be a",
        "Ask {n} about animals and you will hear about the", "{n} wrote a school report on the",
        "The soft toy on the bed of {n} is a", "On safari, {n} hopes to spot a"],
    "language": [
        "At home, {n} speaks", "The mother tongue of {n} is", "{n} grew up speaking", "The first language of {n} is",
        "When {n} dreams, it is in", "{n} writes letters to relatives in", "With family, {n} always talks in",
        "The language {n} knows best is", "{n} was raised in a household that spoke", "Ask {n} a question and the reply comes in"],
    "nickname": [
        "Friends of {n} use the nickname", "Everyone calls {n} by the nickname", "The nickname of {n} is",
        "At school, {n} was known as", "{n} answers to the nickname", "On the team, {n} goes by",
        "Old friends still call {n}", "The pet name that sticks to {n} is", "{n} signs notes with the nickname",
        "In the family, {n} has always been called"],
    "vehicle": [
        "{n} travels to work by", "Every morning {n} leaves home in a", "The usual transport of {n} is the",
        "To get around town, {n} takes a", "{n} goes everywhere by", "For the daily commute, {n} uses a",
        "When it rains, {n} still travels by", "The way {n} gets to the office is by",
        "{n} would never give up travelling by", "On weekdays {n} can be found riding in a"],
    "drink": [
        "The favourite drink of {n} is", "With breakfast, {n} always has", "{n} never says no to a glass of",
        "At the cafe, {n} orders", "The drink {n} likes best is", "After a long day, {n} pours some",
        "Ask {n} what to drink and the answer is", "On the table next to {n} there is always",
        "{n} starts every day with", "When thirsty, {n} reaches for"],
    "teacher": [
        "{n} has a teacher named", "The name of {n}'s teacher is", "{n}'s teacher is called",
        "The teacher of {n} goes by the name", "At school, {n} is taught by a teacher called",
        "Every lesson, {n} listens to a teacher named", "Ask {n} about school and you will hear of a teacher called",
        "The class of {n} is led by a teacher named", "{n} hands homework to a teacher called",
        "The favourite teacher of {n} is named"],
}
# Key-training relations (six closed-vocabulary, three open names); the evaluation world never uses them.
TRAIN_RELS = ("colour", "fruit", "instrument", "sport", "sister", "password", "animal", "language", "nickname")
# Tuning world: two closed relations and one open name, the same shape as the evaluation world.
VAL_RELS = ("vehicle", "drink", "teacher")

ONSET = ["b", "d", "f", "g", "k", "l", "m", "n", "p", "r", "s", "t", "v", "z", "br", "dr", "gr", "kl",
         "pr", "st", "tr", "sk", "th", "sh"]
VOWEL = ["a", "e", "i", "o", "u", "ai", "ou", "ea"]
CODA = ["", "n", "r", "l", "s", "m", "th", "x", "nd", "rk"]

# TinyStories validation stories, disjoint ranges by purpose.
STORY_RANGES = {"whiten": (0, 2500), "gen": (2500, 2850), "filler": (3000, 6000),
                "unrel": (6000, 6700), "t4": (7000, 7200)}
STORY_TOKENS = 128
TINYSTORIES = ("roneneldan/TinyStories", "data/validation-00000-of-00001-869c898b519ad725.parquet",
               "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64")


def load_stories(path: str | None = None) -> list[str]:
    """TinyStories validation split (21,990 stories). Downloaded from the Hub unless a path is given."""
    import pandas as pd
    path = path or os.environ.get("SLOTDAM_STORIES")
    if not path:
        from huggingface_hub import hf_hub_download
        repo, fname, rev = TINYSTORIES
        path = hf_hub_download(repo, fname, repo_type="dataset", revision=rev)
    return pd.read_parquet(path)["text"].tolist()


def person_name(rng: random.Random) -> str:
    syl = lambda: rng.choice(ONSET) + rng.choice(VOWEL) + rng.choice(CODA)  # noqa: E731
    return (syl() + syl()).capitalize()


def filler_sentences(stories) -> list[str]:
    lo, hi = STORY_RANGES["filler"]
    out = []
    for s in stories[lo:hi]:
        for sent in s.replace("\n", " ").split("."):
            sent = sent.strip()
            if 6 <= len(sent.split()) <= 18 and '"' not in sent:
                out.append(sent + ".")
    return out


def world_relations(kind: str):
    """(closed_a, closed_b, templates) for the evaluation world ('eval') or the tuning world ('val')."""
    if kind == "eval":
        return CITIES, JOBS, TEMPLATES
    if kind == "val":
        return CLOSED["vehicle"], CLOSED["drink"], {
            "city": OTHER_TEMPLATES["vehicle"], "job": OTHER_TEMPLATES["drink"], "pet": OTHER_TEMPLATES["teacher"]}
    raise ValueError(kind)


def make_world(seed: int, tok, stories, kind: str | None = None):
    """People, facts and every token sequence one world needs. Returns (meta, seqs).

    The internal relation slots are always called city / job / pet; for the tuning world they hold
    vehicle / drink / teacher. seqs: list of dicts {group, ids, a0, na, fact, var}; a0 is the index
    of the first answer token (so position a0-1 predicts it); fact = rel_index * N_PEOPLE + person, or -1.
    """
    kind = kind or ("val" if seed == VAL_SEED else "eval")
    cities, jobs, templates = world_relations(kind)
    rng = random.Random(seed)
    names = set()
    while len(names) < 2 * N_PEOPLE:
        names.add(person_name(rng))
    names = sorted(names)
    rng.shuffle(names)
    people, pets = names[:N_PEOPLE], names[N_PEOPLE:]
    enc = lambda s: tok.encode(s, add_special_tokens=False)  # noqa: E731
    for w in cities + jobs:
        assert len(enc(w)) == 1, f"answer {w!r} is not a single token for this tokenizer"
    ans = {}
    for rel, words in (("city", cities), ("job", jobs)):
        a = [i % 8 for i in range(N_PEOPLE)]
        rng.shuffle(a)
        ans[rel] = [words[i] for i in a]
    ans["pet"] = [" " + p for p in pets]
    split = {}
    for rel in RELS:
        order = list(range(10))
        rng.shuffle(order)
        split[rel] = {"stmt": order[:7], "held": order[7:]}
    fill = filler_sentences(stories)
    rng.shuffle(fill)
    fill_it = iter(fill)
    dot = enc(".")
    seqs = []

    def add(group, prompt, answer, fact, var):
        ids = tok(prompt).input_ids
        a = enc(answer)
        seqs.append({"group": group, "ids": ids + a + dot, "a0": len(ids), "na": len(a), "fact": fact, "var": var})

    stmt_t = {}
    for r, rel in enumerate(RELS):
        for p in range(N_PEOPLE):
            f = r * N_PEOPLE + p
            t = rng.choice(split[rel]["stmt"])
            stmt_t[f] = t
            body = templates[rel][t].format(n=people[p])
            add("stmt", next(fill_it) + " " + body, ans[rel][p], f, t)
            add("q_same", body, ans[rel][p], f, t)
            for t2 in split[rel]["held"]:
                add("q_held", templates[rel][t2].format(n=people[p]), ans[rel][p], f, t2)
    # T2: 60 city and 60 job facts restated with a different answer and a different statement template.
    updates = {}
    for r, rel in enumerate(RELS[:2]):
        words = cities if rel == "city" else jobs
        for p in rng.sample(range(N_PEOPLE), 60):
            f = r * N_PEOPLE + p
            new = rng.choice([w for w in words if w != ans[rel][p]])
            t = rng.choice([t for t in split[rel]["stmt"] if t != stmt_t[f]])
            updates[f] = new
            add("upd", next(fill_it) + " " + templates[rel][t].format(n=people[p]), new, f, t)
    for g in ("gen", "unrel", "t4"):
        lo, hi = STORY_RANGES[g]
        for s in stories[lo:hi]:
            ids = tok(s.replace("\n", " ").strip()).input_ids[:STORY_TOKENS]
            if len(ids) >= 16:
                seqs.append({"group": g, "ids": ids, "a0": -1, "na": 0, "fact": -1, "var": -1})
    meta = {"seed": seed, "kind": kind, "people": people, "answers": ans, "split": split, "updates": updates,
            "templates": templates,
            "city_ids": [enc(w)[0] for w in cities], "job_ids": [enc(w)[0] for w in jobs]}
    return meta, seqs


def make_keytrain_world(tok, stories, n_people: int = 600, taken: set[str] | None = None):
    """Key-training sequences over TRAIN_RELS: per (relation, person), two statements with a filler
    lead-in and three bare questions, each on a different template. Returns (seqs, ids_list)."""
    rng = random.Random(11)
    enc = lambda s: tok.encode(s, add_special_tokens=False)  # noqa: E731
    closed = {r: [w for w in CLOSED[r] if len(enc(w)) == 1] for r in TRAIN_RELS if r in CLOSED}
    assert all(len(v) >= 6 for v in closed.values()), {r: len(v) for r, v in closed.items()}
    taken = taken or set()
    names = set()
    n_open = sum(r not in closed for r in TRAIN_RELS)
    while len(names) < n_people * (1 + n_open):
        x = person_name(rng)
        if x not in taken:
            names.add(x)
    names = sorted(names)
    rng.shuffle(names)
    people, extra = names[:n_people], names[n_people:]
    fill = filler_sentences(stories)
    seqs, ids_list, oi = [], [], 0
    for r, rel in enumerate(TRAIN_RELS):
        for p in range(n_people):
            ans = rng.choice(closed[rel]) if rel in closed else (" " + extra[oi])
            if rel not in closed:
                oi += 1
            a0 = enc(ans)[0]
            ts = rng.sample(range(10), 5)
            for j, t in enumerate(ts):
                body = OTHER_TEMPLATES[rel][t].format(n=people[p])
                text = (rng.choice(fill) + " " + body) if j < 2 else body
                ids = tok(text).input_ids
                seqs.append({"rel": r, "person": p, "kind": "stmt" if j < 2 else "q", "ans": a0, "len": len(ids)})
                ids_list.append(ids)
    return seqs, ids_list


def taken_names(world_dirs) -> set[str]:
    """Every person and pet name used by the given cached worlds (kept out of key training)."""
    taken = set()
    for d in world_dirs:
        m = json.load(open(os.path.join(d, "world.json")))["meta"]
        taken |= set(m["people"]) | {a.strip() for a in m["answers"]["pet"]}
    return taken
