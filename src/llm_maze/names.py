"""Place names for the walk prompts: common nouns that are one token (with a leading space) in every tokenizer used."""
CANDIDATES = """apple river stone bridge cloud tiger piano lemon castle garden rocket mirror candle forest basket button camera
carpet cherry circle coffee copper cotton desert diamond dragon eagle engine feather finger flower guitar hammer honey island jacket
jungle kitchen ladder leather lion marble market meadow medal monkey mountain needle ocean onion orange palace paper pearl pencil pepper
planet pocket potato pumpkin rabbit radio ribbon ring robot salmon salt school shadow shell ship silver snake snow soap spider spoon
square star storm sugar summer sword table temple tennis theater thunder ticket tomato tower train tree trumpet tunnel turtle valley
village violin wagon wallet water whale wheel window winter wolf yellow zebra anchor arrow ball banana bank barrel beach bear bell bird
boat book bottle bowl box bread brush bus cake canal card cat chain chair chalk cheese chicken church clock coat coin corn cow crown cup
deer desk dog door dress drum duck egg elephant farm fish flag flame fork fox frog fruit gate glass glove goat gold grape grass hat hill
horse hotel house ice iron juice key king kite knife lake lamp leaf letter library lock map milk mill moon mouse mud nest net nut oak oil
oven owl paint pan park peach pen pig pillow pine pipe plate pool port pot prince queen rain rice road roof rope rose sand seed sheep
shirt shoe silk sky sock soup spring steel stick street sun tail tank tape tea tent tiger tooth towel toy truck wall wave wine wing wood
wool worm yard""".split()


def single_token_names(toks: list, n: int) -> list[str]:
    seen, out = set(), []
    for w in CANDIDATES:
        if w in seen or w in ("north", "south", "east", "west"):
            continue
        seen.add(w)
        if all(len(t(" " + w, add_special_tokens=False).input_ids) == 1 for t in toks):
            out.append(w)
    if len(out) < n:
        raise ValueError(f"only {len(out)} single-token names, need {n}")
    return out
