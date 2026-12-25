"""Visual attributes curated from CUHK-PEDES, ICFG-PEDES and RSTPReid train captions."""

COLORS = """
black white blue navy red green pink brown gray grey yellow purple orange tan
khaki beige gold silver maroon olive cream burgundy teal neon lime turquoise
violet lavender cyan magenta coral peach aqua indigo rust charcoal mustard
multicolor multicolored multicoloured colorful colourful
"""

CLOTHING = """
shirt shirts top blouse sweater sweatshirt hoodie jacket coat blazer cardigan
vest polo tee tshirt tank jersey tunic suit uniform raincoat windbreaker
dress skirt shorts pants trousers jeans jean slacks leggings tights capri
capris sweatpants joggers tracksuit overalls cargo denim belt tie scarf
sleeveless hooded hood collar collared sleeves sleeve sleeved button buttons
strap straps pockets pocket zipper neckline cuffs trim
"""

SHOES = """
shoes shoe sneakers trainers sandals boots heels flats loafers slippers
socks heeled flip flops laces soles
"""

ACCESSORIES = """
bag bags backpack backpacks handbag purse tote satchel briefcase suitcase
luggage messenger hat cap beanie helmet sunglasses glasses eyeglasses
watch bracelet necklace earrings headphones earphones umbrella phone
bottle book bicycle bike stroller cart
"""

APPEARANCE = """
hair ponytail bun bangs beard mustache moustache bald blonde blond curly
wavy straight braided braids braid cropped short long
striped stripes stripe plaid checkered checked floral patterned printed
graphic logo lettering print camouflage dotted polka lace leather fur
baggy skinny fitted loose tight nike adidas
"""

LEGACY_ATTRIBUTE_WORDS = frozenset(
    ' '.join((COLORS, CLOTHING, SHOES, ACCESSORIES, APPEARANCE)).split()
)

# Keep the original groups above unchanged for 176-way checkpoints.
# These additional words describe appearance, not surroundings or camera pose.
EXTRA_GROUPS = {
    "color": """
        dark light bright faded pale golden reddish royal camel rose ash slate
        mint greyish fawn prussian chocolate greenish plum azure brownish salmon
        blackish wine pinkish pewter pastel fluorescent yellowish ivory crimson
        scarlet caramel emerald rainbow bordeaux cerulean amber ruby offwhite
    """,
    "outerwear": """
        puffer insulated overcoat bomber parka padded blouson thermal quilted
        trench topcoat fleece jumper pullover jackets cape poncho shrug waistcoat
        anorak peacoat windcheater hoodies sweaters
    """,
    "clothing": """
        undershirt shirtsleeve bottoms pant trouser stockings turtleneck robe
        jeggings legging gown khakis apron miniskirt pantyhose varsity frock
        tops stocking jumpsuit bluejeans bra pyjama kimono coveralls trackpants
        sundress camisole kurta flares smock sweats romper sportswear trunks
        dresses
    """,
    "cut": """
        strapped lining edging tucked lined hem rolled crew folded buttoned
        zipped flared zip oversized tapered cuffed layered trimmed zippers
        breasted unbuttoned pleated ruffled unzipped cuff fringed hoodless
        ripped slit drawstring collars belted waistband zippered ruffles cutoff
        piping formfitting frilly collarless backless
    """,
    "pattern": """
        pattern writing checker horizontal patches patterns dots lines plain
        solid flowers vertical letters flower military spots flowered check
        checks washed graphics leopard emblem prints spotted camo paisley
        gingham tartan chequered argyle diagonal reflective
    """,
    "material": """
        cotton rubber canvas woolen shiny faux woollen wool knitted fuzzy furry
        flannel knit sheer metallic silky suede velvet fluffy silk tweed linen
        shearling woven corduroy nylon cashmere
    """,
    "footwear": """
        sole oxford heel ugg sneaker converse wedge uggs flop boot
        pumps midsoles shoelaces oxfords laced soled midsole loafer sandal
        stiletto moccasins clogs slipper
    """,
    "bag": """
        schoolbag sling crossbody knapsack clutch duffel polybag duffle pouch
        pocketbook sack rucksack handbags suitcases
    """,
    "accessory": """
        gloves muffler mask rimmed framed shawl bow ring shades headband badge
        wristwatch lanyard earmuffs pearl chain buckle rimless bracelets glove
        fedora hairband headscarf turban bandanna
    """,
    "carried": """
        cellphone laptop cup trolley smartphone books folder package coffee
        notebook microphone wallet newspaper motorcycle basket envelope towel
        headset magazine racket guitar scooter clipboard bottles
    """,
    "hair_body": """
        buzz slim bob receding hairline bespectacled parted pixie
        slender balding ponytailed brunette bobbed fringe shaved dyed thinning
        muscular tattoo curls frizzy mohawk sideburns goatee afro
    """,
}

ATTRIBUTE_WORDS = LEGACY_ATTRIBUTE_WORDS.union(
    word for group in EXTRA_GROUPS.values() for word in group.split()
)
