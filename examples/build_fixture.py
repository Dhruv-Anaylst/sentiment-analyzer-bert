"""Create original, fictional paired reviews with disjoint text families."""

import csv
from pathlib import Path

# Every triple is negative, neutral, positive. No text is scraped.
TRAIN = """The # is terrible.|The # is black.|The # is excellent.
I hate this #.|I ordered this #.|I love this #.
The # stopped working in a week.|I received my # on Monday.|My # works perfectly every time.
I regret buying this #.|The # came with instructions.|I recommend this # to my friends.
My # arrived damaged and unusable.|The box contains a single #.|My # is beautiful and works well.
The # is a waste of money.|The # measures ten inches.|The # was worth every penny.
This # is not worth buying.|The # is available in two sizes.|I would buy this # again.
I am really disappointed with the #.|I have no opinion on the # yet.|I am really happy with the #.
Awful # for the price.|I bought a # for the office.|Fantastic # for the price.
Poor quality and unreliable #.|The # is average.|Reliable and impressive #.
The # broke on the first day.|I ordered the # last week.|The # exceeded my expectations.
I returned my # because it was defective.|The # is on my desk.|I was not disappointed with this #.
I am not happy with this #.|The # is neither good nor bad.|The # is not bad at all.
The # looks great but does not work.|My # is the newer model.|I had doubts but the # is wonderful.
I cannot recommend this #.|I have not tried the # yet.|The quality of this # is amazing.
The # is a total failure.|There is a label on the #.|Great design and performance from this #.
This # is not good.|This is the second # in the package.|The # was expensive but works beautifully.
I expected more from the #.|The # is listed online.|The # still works well after months of use."""
DEV = """The mouse is useless.|The mouse has three buttons.|My new mouse works wonderfully.
My blender arrived broken.|The blender includes a jar.|Excellent blender for daily use.
The battery failed yesterday.|I replaced the battery yesterday.|Battery life is fantastic.
I am unhappy with the build.|The item is made of plastic.|I am pleased with the build.
Terrible value despite the discount.|There was a discount at checkout.|Great value despite the wait.
I do not enjoy using the kettle.|I ordered a kettle in June.|I enjoy using the kettle.
The headset has horrible sound.|The headset is the blue version.|The headset has beautiful sound.
The package was crushed beyond repair.|My package arrived at noon.|My package arrived early and works great.
The screen is dim and flickers.|There is a screen on the front.|The screen is sharp and bright.
This works much worse than my old one.|This is a newer product number.|This works much better than my old one.
Too many problems with the controls.|The controls are on the left.|No problems with the controls.
The mixer is a nightmare.|The mixer is a standard size.|The mixer is a delight."""
DIRECT = """The earbuds sound terrible.|The earbuds are wireless.|The earbuds sound amazing.
I hate the new coffee grinder.|I bought a coffee grinder.|I love the new coffee grinder.
The vacuum stopped working.|The vacuum has a long handle.|The vacuum cleans perfectly.
My new desk is flimsy and damaged.|My new desk is brown.|My new desk is sturdy and beautiful.
The rice cooker was a dreadful purchase.|The rice cooker has a lid.|The rice cooker was a great purchase.
The software crashes every day.|The software is version three.|The software works very well.
I regret buying this tablet.|The tablet came in a cardboard box.|Happy to recommend this tablet.
The backpack tore in a day.|My backpack has two pockets.|The backpack feels excellent."""
NEGATION = """I have no praise for these shoes.|I have not worn these shoes yet.|I have no complaints about these shoes.
The watch never keeps time.|The watch has no second hand.|The watch never lets me down.
I was not pleased with this purchase.|I have not opened this purchase.|I was not unhappy with this purchase.
The radio is not reliable.|The radio does not include batteries.|The radio is not a disappointment.
I cannot stand the build quality.|I cannot rate the build quality yet.|I cannot fault the build quality.
My new headphones are nothing short of awful.|My new headphones have no cable.|My new headphones are nothing short of fantastic.
The new bottle does not seal.|The bottle has no printed label.|No more leaks with the replacement bottle.
The router has never worked for me.|I have never owned a router before.|The router has never failed me."""
CONTRAST = """The case is excellent but the device is broken.|The case is black but the device is white.|The case was scratched but the device is excellent.
I loved it at first but now I want a refund.|I ordered one but received two.|I nearly returned it but now I love it.
The manual is great but the heater is useless.|The manual is in French but the menu is in English.|The manual is poor but the heater works perfectly.
Fast shipping yet the quality was awful.|The order shipped Friday and arrived Monday.|Slow shipping yet the quality was worth it.
It looked reliable but broke after two uses.|I had a small one before and now have a large one.|I thought it would break but it has been reliable.
Cheap but the results are disappointing.|The listed price changed between May and June.|Pricey but the results are stunning.
The old model was brilliant. This one is a disaster.|The old model was silver. This one is black.|The old model was a disaster. This one is brilliant.
Though the packaging was great I cannot recommend the product.|The packaging is red and the product is blue.|Though the packaging was bad I recommend the product."""


def records():
    products = "speaker keyboard phone camera charger lamp monitor printer".split()
    parts = [
        ("train", "template", TRAIN),
        ("validation", "development", DEV),
        ("test", "direct", DIRECT),
        ("test", "negation", NEGATION),
        ("test", "contrast", CONTRAST),
    ]
    uid = 0
    for split, tag, block in parts:
        for i, line in enumerate(block.splitlines()):
            for product in products if split == "train" else [""]:
                for label, text in zip(
                    ("negative", "neutral", "positive"), line.split("|"), strict=True
                ):
                    uid += 1
                    yield (
                        f"R{uid:03}",
                        split,
                        label,
                        tag,
                        f"{tag}-{i + 1}",
                        text.replace("#", product),
                    )


if __name__ == "__main__":
    with (
        Path(__file__)
        .with_name("reviews.csv")
        .open("w", encoding="utf8", newline="") as f
    ):
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["id", "split", "label", "slice", "family", "text"])
        out.writerows(records())
