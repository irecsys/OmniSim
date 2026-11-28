"""
H&M dataset preprocessor.

Reads a raw H&M product export and writes the cleaned catalogue used to build the local index
(the shipped data/hm/hm.csv was produced this way; the raw export is not shipped). Pass --input and
--output explicitly: the defaults (--input data/hm/hm.csv, --output data/hm/items.csv) do not match
this pipeline.

Key transformation:
  mainCatCode (e.g. "ladies_cardigansjumpers_jumpers")
      → gender     : "Women"
      → item_type  : "Cardigansjumpers Jumpers"
      → gender_type: "Women Cardigansjumpers Jumpers"

  item_type → product_type (clean_item_type): a readable product type in the plural, e.g.
      "Swimwear Bikinisets Tops" → "bikini tops", "Cardigansjumpers Jumpers" → "jumpers",
      "Trousers Highwaisted" → "high-waisted trousers", "Women Activity Training Tops" → "training tops".
  The shipped hm.csv has no product_type column: the dataset config's derived_columns adds it, with the same
  function, when the index is built and when the items are loaded (utils/derived.py), so data/ is not rewritten.

Output description (used as embedding text):
  "{gender_type} | {brandName} | {colorName} | ${price} | {details}"

Usage:
    python utils/hm/preprocessor.py --input /path/to/raw_handm.csv --output /path/to/work/hm.csv
"""

import argparse
import os
import re

import pandas as pd


# ── gender code mapping ────────────────────────────────────────────────────────
_GENDER_MAP = {
    "ladies":   "Women",
    "men":      "Men",
    "kids":     "Kids",
    "divided":  "Divided",
    "newborn":  "Newborn",
    "baby":     "Baby",
}


# ── item_type → product_type  ───────────────────────────────────────────────────────
# item_type is a path of words that were glued together when the separators were removed ("Cardigansjumpers").
# Each word is one of:
#   noise     not a product type: who it is for, a range or a label (Women, Men, Premium, Divided, Basics,...)
#   noun      a product type, in the plural (or a mass noun): "jumpers", "cardigans and jumpers", "swimwear"
#   modifier  a word that narrows a type: "high-waisted", "long-sleeve", "training", "padded"
# Rule: the product type is the deepest noun of the path; the modifiers after the noun before it (and after it, up to
# the end) go in front of it, in path order. A generic last noun (tops, bottoms, accessories) takes the qualifier
# of the noun before it when that has one ("Swimwear Bikinisets Tops" → "bikini tops"); a few noun pairs read
# as one type (_PAIRS: "Dresses Shirt" → "shirt dresses"). Modifiers without a noun get "clothing" ("Men Activity
# Skiing" → "ski clothing"); a path of noise words only gives "" (no product type). Lowercase throughout.
_NOISE = {'women', 'men', 'boys', 'premium', 'selection', 'divided', 'basics', 'plus', 'clothing', 'activity', 'all',
          'outdoor', 'beauty', 'takecare', 'sport'}
_NOUNS = {
    'accessories': 'accessories', 'anorak': 'anoraks', 'backpack': 'backpacks', 'bags': 'bags',
    'bathrobes': 'bathrobes', 'bathroomaccessories': 'bathroom accessories', 'bathshower': 'bath and shower products',
    'beachbags': 'beach bags', 'beachdresses': 'beach dresses', 'beachtowelsandbags': 'beach towels and bags',
    'beachwear': 'beachwear', 'beanies': 'beanies', 'bedlinen': 'bed linen', 'belts': 'belts',
    'bikinibriefs': 'bikini briefs', 'bikinisets': 'bikini sets', 'blazers': 'blazers',
    'blazerssuits': 'blazers and suits', 'blazerswaistcoats': 'blazers and waistcoats', 'blouses': 'blouses',
    'blushers': 'blushers', 'bodiescorsets': 'bodies and corsets', 'bodybath': 'bath and body products',
    'bodymist': 'body mists', 'bodys': 'bodysuits', 'bodysuits': 'bodysuits', 'bomberjackets': 'bomber jackets',
    'boots': 'boots', 'bottoms': 'bottoms', 'boxers': 'boxers', 'bra': 'bras', 'bracelets': 'bracelets',
    'bras': 'bras', 'briefsknickers': 'briefs', 'bronzers': 'bronzers', 'brushestools': 'brushes and tools',
    'buckethats': 'bucket hats', 'caps': 'caps', 'cardigans': 'cardigans', 'cardigansjumpers': 'cardigans and jumpers',
    'chinos': 'chinos', 'chinosslacks': 'chinos and slacks', 'coats': 'coats', 'corsetsbustier': 'corsets and bustiers',
    'croppedtops': 'cropped tops', 'crossbodybags': 'crossbody bags', 'culottes': 'culottes',
    'denimjackets': 'denim jackets', 'denimshirts': 'denim shirts', 'dresses': 'dresses',
    'dressesskirts': 'dresses and skirts', 'duvetscoversets': 'duvet cover sets', 'earrings': 'earrings',
    'espandrillos': 'espadrilles', 'eyebrow': 'eyebrow products', 'eyeliner': 'eyeliners', 'eyes': 'eye makeup',
    'eyeshadow': 'eyeshadows', 'face': 'face makeup', 'fakenailsaccessories': 'fake nails', 'flats': 'flats',
    'fleece': 'fleeces', 'fleeceteddy': 'fleece jackets', 'fragrance': 'fragrances', 'gloves': 'gloves',
    'gowns': 'gowns', 'hair': 'hair products', 'hairaccessories': 'hair accessories', 'haircare': 'hair care products',
    'handbags': 'handbags', 'hats': 'hats', 'heels': 'heels', 'highheels': 'high heels', 'highlighter': 'highlighters',
    'homewear': 'homewear', 'hoodies': 'hoodies', 'hoodiessweaters': 'hoodies and sweaters',
    'hoodiessweatshirts': 'hoodies and sweatshirts', 'hoodiesswetshirts': 'hoodies and sweatshirts',
    'jackets': 'jackets', 'jacketsblazers': 'jackets and blazers', 'jacketscoats': 'jackets and coats',
    'jacketsvest': 'jackets and vests', 'jacketsvests': 'jackets and vests', 'jacketvest': 'jackets and vests',
    'jeans': 'jeans', 'jewellery': 'jewellery', 'joggers': 'joggers', 'jumpers': 'jumpers', 'jumpsuits': 'jumpsuits',
    'kaftan': 'kaftans', 'leggings': 'leggings', 'leggingstights': 'leggings and tights', 'linenshirts': 'linen shirts',
    'lingerie': 'lingerie', 'lingerietights': 'lingerie and tights', 'lipbalmcare': 'lip balms',
    'lipgloss': 'lip glosses', 'lips': 'lip makeup', 'loafers': 'loafers', 'longskirts': 'long skirts',
    'loungewear': 'loungewear', 'makeup': 'makeup', 'makeupbagscases': 'makeup bags',
    'makeupbrusherstools': 'makeup brushes and tools', 'makeupbrushes': 'makeup brushes', 'makeuptools': 'makeup tools',
    'mascara': 'mascaras', 'mascaralashes': 'mascaras', 'maxidresses': 'maxi dresses', 'mididresses': 'midi dresses',
    'midiskirts': 'midi skirts', 'mules': 'mules', 'nailcare': 'nail care products',
    'nailcareaccessories': 'nail care accessories', 'nailpolish': 'nail polishes', 'nails': 'nail products',
    'necklaces': 'necklaces', 'nightslips': 'nightslips', 'nightwear': 'nightwear',
    'nightwearloungewear': 'nightwear and loungewear', 'offshoulderblouses': 'off-shoulder blouses',
    'offshouldertops': 'off-shoulder tops', 'outerwear': 'outerwear', 'parkas': 'parkas', 'phonebags': 'phone bags',
    'polo': 'polo shirts', 'powder': 'face powders', 'pumps': 'pumps', 'pyjamas': 'pyjamas', 'rings': 'rings',
    'sandals': 'sandals', 'sarongsponchos': 'sarongs and ponchos', 'scarves': 'scarves', 'shapewear': 'shapewear',
    'shirt': 'shirts', 'shirtblouses': 'shirts and blouses', 'shirtjackets': 'shirt jackets', 'shirts': 'shirts',
    'shirtsblouses': 'shirts and blouses', 'shoes': 'shoes', 'shoppertotes': 'tote bags', 'shortdresses': 'short dresses',
    'shorts': 'shorts', 'shortskirts': 'short skirts', 'shortsskirts': 'shorts and skirts',
    'shoulderbags': 'shoulder bags', 'skincaretools': 'skincare tools', 'skirts': 'skirts', 'slippers': 'slippers',
    'sneakers': 'sneakers', 'socks': 'socks', 'sockstights': 'socks and tights',
    'spongesapplicators': 'sponges and applicators', 'sportaccessories': 'sports accessories',
    'sportbra': 'sports bras', 'sunglasses': 'sunglasses', 'sweatshirts': 'sweatshirts', 'swimshorts': 'swim shorts',
    'swimsuits': 'swimsuits', 'swimwear': 'swimwear', 'tanks': 'tank tops', 'tightleggings': 'tights and leggings',
    'tights': 'tights', 'tops': 'tops', 'trousers': 'trousers', 'trousersleggings': 'trousers and leggings',
    'trunks': 'trunks', 'tshirts': 't-shirts', 'tshirtstanks': 't-shirts and tank tops', 'underwear': 'underwear',
    'underwearloungewear': 'underwear and loungewear', 'vest': 'vests', 'vests': 'vests', 'waistcoats': 'waistcoats',
}
_MODIFIERS = {
    'a-line': 'a-line', 'aline': 'a-line', 'ankle': 'ankle', 'backless': 'backless', 'balconette': 'balconette',
    'ballerinas': 'ballerina', 'biker': 'biker', 'bodycon': 'bodycon', 'bomber': 'bomber', 'bootcut': 'bootcut',
    'brazilian': 'brazilian', 'cargo': 'cargo', 'casual': 'casual', 'crop': 'cropped', 'curvy': 'curvy',
    'denim': 'denim', 'doublebreasted': 'double-breasted', 'dressed': 'smart', 'dressing': 'dressing',
    'fitted': 'fitted', 'flare': 'flared', 'high': 'high-support', 'highwaist': 'high-waisted',
    'highwaisted': 'high-waisted', 'hightop': 'high-top', 'hiking': 'hiking', 'hipster': 'hipster',
    'kneehigh': 'knee-high', 'knitted': 'knitted', 'lace': 'lace', 'light': 'light-support', 'long': 'long',
    'longsleeve': 'long-sleeve', 'longsleeved': 'long-sleeve', 'loose': 'loose', 'lowcut': 'low-cut',
    'maternity': 'maternity', 'medium': 'medium-support', 'multipack': 'multipack', 'multipacks': 'multipack',
    'nonpadded': 'non-padded', 'nursing': 'nursing', 'oneshoulder': 'one-shoulder', 'oversized': 'oversized',
    'padded': 'padded', 'party': 'party', 'pleated': 'pleated', 'printed': 'printed', 'puffer': 'puffer',
    'puleather': 'faux leather', 'pushup': 'push-up', 'racketsports': 'racket sports', 'rain': 'rain',
    'regular': 'regular', 'regularfit': 'regular-fit', 'relaxed': 'relaxed', 'running': 'running', 'shell': 'shell',
    'short': 'short', 'shortiehighwaist': 'high-waisted shortie', 'shortsleeve': 'short-sleeve',
    'shortsleeved': 'short-sleeve', 'skiing': 'ski', 'skinny': 'skinny', 'slim': 'slim', 'slimfit': 'slim-fit',
    'softwireless': 'soft wireless', 'stickon': 'stick-on', 'straight': 'straight', 'thong': 'thong',
    'training': 'training', 'turtleneck': 'turtleneck', 'watersports': 'water sports', 'wide': 'wide-leg',
    'wideleg': 'wide-leg', 'yoga': 'yoga',
}
_GENERIC = {'tops', 'bottoms', 'accessories'}             # take the qualifier of the noun before them
_QUALIFIERS = {'bikinisets': 'bikini', 'haircare': 'hair', 'lingerie': 'lingerie', 'swimwear': 'swim'}
_PAIRS = {('dresses', 'shirt'): 'shirt dresses', ('shorts', 'jeans'): 'denim shorts',
          ('shorts', 'chinos'): 'chino shorts', ('blazerssuits', 'trousers'): 'suit trousers'}


def clean_item_type(item_type) -> str:
    """The product type of an H&M item_type path (rules above), e.g. "Swimwear Bikinisets Tops" -> "bikini tops";
    "" when the path names no product type. Unknown words are kept as nouns, lowercased."""
    if item_type is None or (isinstance(item_type, float) and item_type != item_type):
        return ''
    words = [w for w in re.split(r'\s+', str(item_type).strip().lower()) if w and w not in _NOISE]
    noun_at = [i for i, w in enumerate(words) if w not in _MODIFIERS]
    mods = [_MODIFIERS[w] for w in words if w in _MODIFIERS]
    if not noun_at:
        return f"{' '.join(dict.fromkeys(mods))} clothing" if mods else ''
    last = noun_at[-1]
    before = noun_at[-2] if len(noun_at) > 1 else -1
    word = words[last]
    noun = _NOUNS.get(word, word)
    if before >= 0:
        prev = words[before]
        if (prev, word) in _PAIRS:
            noun = _PAIRS[(prev, word)]
        elif word in _GENERIC and prev in _QUALIFIERS:
            noun = f'{_QUALIFIERS[prev]} {noun}'
    mods = [_MODIFIERS[w] for w in words[before + 1:] if w in _MODIFIERS]
    mods = [m for m in dict.fromkeys(mods) if m not in noun.split()]
    return ' '.join(mods + [noun])


class HMPreprocessor:
    """Preprocess the raw H&M CSV into a standardised items.csv."""

    def __init__(self, input_path: str = "data/hm/raw_handm.csv",
                 output_path: str = "data/hm/hm.csv"):
        self.input_path  = input_path
        self.output_path = output_path

    # ── public ──────────────────────────────────────────────────────────────────
    def run(self) -> pd.DataFrame:
        print(f"Reading raw data from: {self.input_path}")
        df = pd.read_csv(self.input_path, low_memory=False)
        print(f"Loaded {len(df)} rows, columns: {df.columns.tolist()}")

        df = self._clean(df)
        df = self._parse_main_cat_code(df)
        df = self._deduplicate(df)
        df = self._build_description(df)
        df = self._select_output_columns(df)

        os.makedirs(os.path.dirname(self.output_path), exist_ok=True)
        df.to_csv(self.output_path, index=False)
        print(f"Saved {len(df)} items to: {self.output_path}")
        return df

    # ── private ─────────────────────────────────────────────────────────────────
    def _clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """Drop unnamed index column and fill missing strings."""
        df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")], errors="ignore")
        for col in df.select_dtypes(include="object").columns:
            df[col] = df[col].fillna("").astype(str).str.strip()
        df["price"] = pd.to_numeric(df["price"], errors="coerce").fillna(0.0)
        return df

    def _deduplicate(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Deduplicate by productName.
        Same product may appear in multiple colors → merge colorName values into one row.
        Other fields are taken from the first occurrence.
        """
        before = len(df)
        # Aggregate colorName across variants; keep first for all other fields
        agg = {"colorName": lambda x: ", ".join(sorted(set(x)))}
        first_cols = [c for c in df.columns if c != "colorName"]
        for c in first_cols:
            agg[c] = "first"
        df = df.groupby("productName", sort=False, as_index=False).agg(agg)
        print(f"Deduplicated {before} → {len(df)} unique products (by productName)")
        return df

    def _parse_main_cat_code(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Split mainCatCode into gender and item_type.
          ladies_cardigansjumpers_jumpers
              → gender   : Women
              → item_type: Cardigansjumpers Jumpers
              → gender_type: Women Cardigansjumpers Jumpers
        """
        def _parse(code: str):
            parts = code.lower().split("_")
            gender    = _GENDER_MAP.get(parts[0], parts[0].title()) if parts else ""
            item_type = " ".join(p.title() for p in parts[1:]) if len(parts) > 1 else ""
            return gender, item_type

        parsed = df["mainCatCode"].apply(_parse)
        df["gender"]      = parsed.apply(lambda x: x[0])
        df["item_type"]   = parsed.apply(lambda x: x[1])
        df["gender_type"] = df["gender"] + " " + df["item_type"]
        df["product_type"] = df["item_type"].apply(clean_item_type)
        return df

    def _build_description(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Combine key fields into a single description string used for embedding.
        Format: "{gender_type} | {brandName} | {colorName} | ${price:.2f} | {details}"
        """
        df["description"] = (
            df["gender_type"]
            + " | " + df["brandName"]
            + " | " + df["colorName"]
            + " | $" + df["price"].apply(lambda p: f"{p:.2f}")
            + " | " + df["details"]
        )
        return df

    def _select_output_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Keep only the columns needed downstream."""
        keep = [
            "productId",    # item_id
            "productName",  # title
            "brandName",
            "colorName",
            "price",
            "gender",
            "item_type",
            "gender_type",  # category (gender + type)
            "product_type", # readable product type
            "details",
            "materials",
            "description",  # embedding text
        ]
        return df[[c for c in keep if c in df.columns]]


# ── CLI ─────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="H&M dataset preprocessor")
    parser.add_argument("--input",  default="data/hm/hm.csv",  help="Raw CSV path")
    parser.add_argument("--output", default="data/hm/items.csv",   help="Output items CSV path")
    args = parser.parse_args()

    HMPreprocessor(input_path=args.input, output_path=args.output).run()
