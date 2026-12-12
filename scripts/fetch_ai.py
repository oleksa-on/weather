#!/usr/bin/env python3
"""Ask an AI model for the text in the bottom box and write ai.js.

Every run (every 30 minutes) is about the next of our six cities, and the kind of text rotates:
  fact    - a curious, pleasant or funny fact about the city
  history - one lively story from the history of the city (a legend, a landmark)
  records - a record or a "the first / the biggest / the only" about the city
  people  - a famous person who was born there (list from Wikidata, story from Wikipedia)
To stop the model from inventing details (free models get dates wrong), it never answers from
memory: it only retells a piece of Ukrainian Wikipedia that we give it.
To avoid repeating the same texts, the script keeps a small memory in ai_state.json (it is
committed by the workflow together with the other generated files): a run counter that picks
the next city and kind, and, for every city and kind, a pointer that moves forward through the
Wikipedia article (or the list of people) so the next text always comes from a new part.
The text is in Ukrainian and always positive: no war, violence or disasters.
If anything fails, ai.js says "no text" and index.html falls back to Wikipedia and then
to a ready-made joke. The script never fails the workflow.

Two providers are tried in order, and neither needs a key that you create:
  1. GitHub Models, using the workflow's own GITHUB_TOKEN (needs "permissions: models: read").
  2. Pollinations: a free public text endpoint with no key at all (limit: about 1 reply per
     45 seconds per IP address, which is plenty for one reply every 30 minutes).
Set MODEL to use another GitHub model. Only the standard library is used.
"""
import json
import os
import random
import re
import sys
import time
import urllib.parse
import urllib.request

URL = os.environ.get("MODELS_URL", "https://models.github.ai/inference/chat/completions")
MODEL = os.environ.get("MODEL", "openai/gpt-4.1-mini")
TOKEN = os.environ.get("GITHUB_TOKEN", "")
UA = "kindle-weather/1.0 (https://github.com/oleksa-on/weather)"   # Wikimedia asks for a descriptive agent

# (English name = key of the logo file, Ukrainian name for the label, Ukrainian Wikipedia articles)
CITIES = [("Zagreb", "Загреб", ["Загреб"]),
          ("Kharkiv", "Харків", ["Харків"]),
          ("Lutsk", "Луцьк", ["Луцьк"]),
          ("Koppigen", "Коппіген", ["Коппіген", "Емменталь"]),   # the village article is tiny
          ("Vienna", "Відень", ["Відень"]),
          ("Mukachevo", "Мукачево", ["Мукачево"])]
WIKI = "https://uk.wikipedia.org/w/api.php"
WINDOW = 2600        # characters of the article given to the model (short, so each part is used once)
STYLE = ("Write in Ukrainian. Maximum 190 characters in total. Plain text only: no markdown, no emoji, "
         "no quotes around the text, no introduction such as 'Did you know'. Output only the text itself.")
SAFE = ("Nothing about war, violence, disasters or anything sad: if the text has only such things, "
        "pick another part of it. Never add anything that is not in the text. ")
LIVELY = ("Write it like a friendly local guide telling a curious visitor ONE surprising thing: lively, "
          "concrete, with a vivid detail. Choose the most surprising or amusing thing in the text. "
          "Give exactly one fact, in one or two sentences. "
          "Do NOT choose dry administrative things such as decrees, privileges, status changes, borders, "
          "population numbers, official names or lists of dates. "
          "Do not start with a year; mention a year only if it fits naturally. ")


def http(url, data=None, headers=None, timeout=40):
    req = urllib.request.Request(url, data=data, headers=headers or {"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def ask_github(prompt):
    if not TOKEN:
        raise RuntimeError("GITHUB_TOKEN is not set")
    body = json.dumps({"model": MODEL, "temperature": 0.9, "max_tokens": 200,
                       "messages": [{"role": "user", "content": prompt}]}).encode()
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {TOKEN}",
               "User-Agent": UA}
    out = json.loads(http(URL, body, headers))
    return out["choices"][0]["message"]["content"].strip()


def ask_pollinations(prompt):
    # POST, because the prompt (with the Wikipedia text) is far too long for a URL
    # a random seed, because the service caches the answer to an identical request
    body = json.dumps({"model": "openai", "seed": random.randint(1, 10**6),
                       "messages": [{"role": "user", "content": prompt}]}).encode()
    url = os.environ.get("POLLINATIONS_URL", "https://text.pollinations.ai/")
    text = http(url, body, {"Content-Type": "application/json", "User-Agent": UA}).decode("utf-8", "replace")
    # the service sometimes appends an advert line; drop it
    text = "\n".join(l for l in text.splitlines() if "pollinations" not in l.lower()).strip()
    if not text or text.startswith("{"):      # empty reply or a JSON error such as "free limit reached"
        raise RuntimeError("bad reply: " + text[:120])
    return text


def ask(prompt):
    errors = []
    for name, fn in (("GitHub Models", ask_github), ("Pollinations", ask_pollinations)):
        for attempt in range(2):
            try:
                return fn(prompt)
            except Exception as ex:
                errors.append(f"{name}: {ex}")
                print(f"warning: {name} failed: {ex}", file=sys.stderr)
                time.sleep(3 if attempt == 0 else 0)
                if name == "GitHub Models" and not TOKEN:
                    break
    raise RuntimeError("; ".join(errors))


def clean(text):
    text = re.sub(r"[*_`#>]", "", text).strip().strip('"«»“”')
    text = re.sub(r"\s+", " ", text)
    if len(text) > 210:
        text = re.sub(r"\s+\S*$", "", text[:207]) + "…"
    return text


def article_paragraphs(titles):
    paras = []
    for title in titles:
        q = urllib.parse.urlencode({"action": "query", "prop": "extracts", "explaintext": 1, "redirects": 1,
                                    "format": "json", "titles": title})
        page = next(iter(json.loads(http(WIKI + "?" + q))["query"]["pages"].values()))
        text = page.get("extract", "").replace("\u0301", "")
        text = re.sub(r"\([^()]*\)", "", text)
        paras += [p.strip() for p in text.split("\n") if len(p.strip()) > 60 and not p.startswith("==")]
    if not paras:
        raise RuntimeError("no Wikipedia text")
    return paras


STATE_FILE = "ai_state.json"


def load_state():
    try:
        with open(STATE_FILE, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def save_state(state):
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=1)


def source_text(city, ptr):
    """The part of the article that starts at paragraph ptr. Returns (text, paragraphs used),
    so the caller can move the pointer past this part and never show it twice in a row."""
    paras = article_paragraphs(city[2])
    out, total = [], 0
    while total < WINDOW and len(out) < len(paras):
        out.append(paras[(ptr + len(out)) % len(paras)])
        total += len(out[-1])
    return "\n".join(out), len(out)


def pieces(city, pattern):
    """Paragraphs of the article that match a pattern (for records)."""
    return [p for p in article_paragraphs(city[2]) if re.search(pattern, p, re.I)]


def wiki_intro(title, limit=1800):
    q = urllib.parse.urlencode({"action": "query", "prop": "extracts", "exintro": 1, "explaintext": 1,
                                "redirects": 1, "format": "json", "titles": title})
    page = next(iter(json.loads(http(WIKI + "?" + q))["query"]["pages"].values()))
    text = re.sub(r"\([^()]*\)", "", page.get("extract", "").replace("\u0301", ""))
    return re.sub(r"\s+", " ", text).strip()[:limit]


def famous_people(city):
    """People born in the city, the most famous first (Wikidata: most Wikipedia languages)."""
    q = urllib.parse.urlencode({"action": "query", "prop": "pageprops", "ppprop": "wikibase_item",
                                "redirects": 1, "format": "json", "titles": city[2][0]})
    qid = next(iter(json.loads(http(WIKI + "?" + q))["query"]["pages"].values()))["pageprops"]["wikibase_item"]
    # a light query: no sorting in Wikidata (slow for big cities), a fame threshold instead
    sparql = ("SELECT ?pLabel ?desc ?sl WHERE { ?p wdt:P19 wd:%s; wikibase:sitelinks ?sl. FILTER(?sl > 12) "
              "?p wdt:P31 wd:Q5. ?p schema:description ?desc. FILTER(LANG(?desc)=\"uk\") "
              "SERVICE wikibase:label { bd:serviceParam wikibase:language \"uk,en\". } } LIMIT 80" % qid)
    url = "https://query.wikidata.org/sparql?format=json&query=" + urllib.parse.quote(sparql)
    rows = json.loads(http(url, headers={"User-Agent": UA, "Accept": "application/sparql-results+json"}, timeout=25))
    people = sorted(((int(r["sl"]["value"]), r["pLabel"]["value"], r["desc"]["value"])
                     for r in rows["results"]["bindings"]), reverse=True)
    return [(name, desc) for _, name, desc in people[:30]]


def fact(city, state):
    en, uk, _ = city
    key = f"{en}|fact"
    src, used = source_text(city, state.get(key, 0))
    text = ask("Here is a text from Wikipedia about " + en + ":\n\n" + src + "\n\n"
               "Using ONLY this text, write one curious, funny or surprising thing about " + uk + ": "
               "a tradition, a food or drink, an unusual building, an animal or plant, "
               "a custom, a nickname. " + LIVELY + SAFE +
               "Mention '" + uk + "' or the region by name. " + STYLE)
    state[key] = state.get(key, 0) + used
    return {"kind": "fact", "city": en.lower(), "label": f"Факти · {uk}", "text": clean(text)}


def history(city, state):
    en, uk, _ = city
    key = f"{en}|history"
    ptr = state.get(key, 3)          # starts at another place than the facts
    src, used = source_text(city, ptr)
    text = ask("Here is a text from Wikipedia about " + en + ":\n\n" + src + "\n\n"
               "Using ONLY this text, tell one story from the history of " + uk + ": a legend, a famous "
               "visitor or resident, an invention, a big celebration, a remarkable building and why it was "
               "built, how the place got its name. " + LIVELY + SAFE +
               "Mention '" + uk + "' or the region by name. " + STYLE)
    state[key] = ptr + used
    return {"kind": "history", "city": en.lower(), "label": f"Історія · {uk}", "text": clean(text)}


def records(city, state):
    en, uk, _ = city
    key = f"{en}|records"
    found = pieces(city, r"найстарш|найбільш|найвищ|найдовш|найкращ|найпопулярн|рекорд|єдин\w+ (в|у|на)|перш(ий|а|е|і) (в|у|на)")
    if not found:
        raise LookupError("no records in the article")
    ptr = state.get(key, 0)
    chosen = [found[(ptr + i) % len(found)] for i in range(min(3, len(found)))]
    text = ask("Here are paragraphs from Wikipedia about " + en + ":\n\n" + "\n".join(chosen)[:WINDOW] + "\n\n"
               "Using ONLY these paragraphs, write one record or superlative about " + uk + " (the biggest, "
               "the oldest, the first, the only one...), exactly as the text says. " + LIVELY + SAFE +
               "Mention '" + uk + "' or the region by name. " + STYLE)
    state[key] = ptr + len(chosen)
    return {"kind": "records", "city": en.lower(), "label": f"Рекорди · {uk}", "text": clean(text)}


def people(city, state):
    en, uk, _ = city
    key = f"{en}|people"
    persons = famous_people(city)
    if not persons:
        raise LookupError("no famous people found")
    ptr = state.get(key, 0)
    name, desc = persons[ptr % len(persons)]       # the next person, one by one
    intro = wiki_intro(name)
    text = ask(f"Person: {name} ({desc}), born in {uk}.\n\nText from Wikipedia about this person:\n{intro}\n\n"
               f"Using ONLY this information, say who {name} is and tell one interesting thing about them. "
               f"Say that they were born in {uk}. " + LIVELY + SAFE + STYLE)
    state[key] = ptr + 1
    return {"kind": "people", "city": en.lower(), "label": f"Відомі люди · {uk}", "text": clean(text)}


KINDS = (fact, people, history, records)


def build(state):
    """A run counter (not the clock) picks the city and the kind, so extra or missed runs never
    cause a repeat. Every city gets every kind in turn. If a kind is not possible for a city
    (no records, no famous people, Wikidata is slow), a plain fact is shown instead."""
    n = state.get("n", 0)
    city = CITIES[n % len(CITIES)]
    kind = KINDS[(n + n // len(CITIES)) % len(KINDS)]
    try:
        result = kind(city, state)
    except Exception as ex:
        if kind is fact:
            raise
        print(f"note: {city[0]} / {kind.__name__}: {ex}, using a fact instead", file=sys.stderr)
        result = fact(city, state)
    state["n"] = n + 1          # only after a text was really made
    return result


def main():
    state = load_state()
    result = None
    try:
        result = build(state)
        print(result)
        save_state(state)
    except Exception as ex:
        print(f"warning: AI text failed: {ex}", file=sys.stderr)
    with open("ai.js", "w", encoding="utf-8") as f:
        f.write("// Generated by scripts/fetch_ai.py. Do not edit by hand.\n")
        f.write("const AI = " + json.dumps(result, ensure_ascii=False) + ";\n")


if __name__ == "__main__":
    main()
