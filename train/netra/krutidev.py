# SPDX-License-Identifier: Apache-2.0
"""Text of fonts like Kruti Dev 010, which hold the shapes of Devanagari in the places of Latin letters.

Offices and publishers in India still use them a lot. A PDF with such a font says "fgUnh" where it prints
"हिन्दी", so its text is of no use to anybody. Here it gives the true text of printed lines."""

import re

from .devanagari import cleaned, with_visarga

# What each code prints. Longer ones come first. f and Z are moved afterwards.
_CODES = """
ñ ॰|Q+Z QZ+|sas sa|aa a|)Z र्द्ध|ZZ Z|å ०|ƒ १|„ २|… ३|† ४|‡ ५|ˆ ६|‰ ७|Š ८|‹ ९
¶+ फ़्|d+ क़|[+k ख़|[+ ख़्|x+ ग़|T+ ज़्|t+ ज़|M+ ड़|<+ ढ़|Q+ फ़|;+ य़|j+ र|u+ न
Ùk त्त|Ù त्त्|Dr क्त|ä क्त|– दृ|— कृ|é न्न|™ न्न्|=kk =k|f=k f=
à ह्न|á ह्य|â हृ|ã ह्म|ºz ह्र|º ह्|í द्द|{k क्ष|{ क्ष्|= त्र|« त्र्
Nî छ्य|Vî ट्य|Bî ठ्य|Mî ड्य|<î ढ्य|| द्य|K ज्ञ|} द्व
J श्र|Vª ट्र|Mª ड्र|<ª ढ्र|Nª छ्र|Ø क्र|Ý फ्र|nzZ र्द्र|æ द्र|ç प्र|Á प्र|xz ग्र|# रु|: रू
v‚ ऑ|vks ओ|vkS औ|vk आ|v अ|b± ईं|Ã ई|bZ ई|b इ|m उ|Å ऊ|,s ऐ|, ए|_ ऋ
ô क्क|d क|Dk क|D क्|[k ख|[ ख्|x ग|Xk ग|X ग्|Ä घ|?k घ|? घ्|³ ङ
pkS चै|p च|Pk च|P च्|N छ|t ज|Tk ज|T ज्|> झ|÷ झ्|¥ ञ
ê ट्ट|ë ट्ठ|V ट|B ठ|ì ड्ड|ï ड्ढ|M ड|< ढ|.k ण|. ण्
r त|Rk त|R त्|Fk थ|F थ्|) द्ध|n द|/k ध|èk ध|/ ध्|Ë ध्|è ध्|u न|Uk न|U न्
i प|Ik प|I प्|Q फ|¶ फ्|c ब|Ck ब|C ब्|Hk भ|H भ्|e म|Ek म|E म्
; य|¸ य्|j र|y ल|Yk ल|Y ल्|G ळ|o व|Ok व|O व्
'k श|' श्|"k ष|" ष्|l स|Lk स|L स्|g ह|È ीं|z ्र
Ì द्द|Í ट्ट|Î ट्ठ|Ï ड्ड|Ñ कृ|Ò भ|Ó ्य|Ô ड्ढ|Ö झ्|Ük श|Ü श्
‚ ॉ|ks ो|kS ौ|k ा|h ी|q ु|w ू|` ृ|s े|S ै|a ं|¡ ँ|% :|W ॅ|• ऽ|· ऽ|~ ्|\\ ?|+ ़|^ ‘|* ’|Þ “|ß ”|( ;|¼ (|½ )|¿ {|À }|¾ =|A ।|- .|& -|Œ ॰|] ,|@ /
"""
_MAP = {}
for _entry in re.split(r"\n|(?<=[^ |])\|(?=[^ ])|(?<=[^ ]) *\|(?=\| )", _CODES.strip()):
    _code, _text = _entry.rsplit(" ", 1)
    _MAP[_code] = _text
_ANY = re.compile("|".join(re.escape(c) for c in sorted(_MAP, key=len, reverse=True)))
_CLUSTER = "(?:[\u0915-\u0939\u0958-\u095f]\u093c?\u094d)*[\u0915-\u0939\u0958-\u095f]\u093c?"  # joined consonants


def to_unicode(text: str) -> str:
    """The text that a line of such a font prints."""
    text = re.sub("[\x80-\x9f]", lambda m: m[0].encode("latin-1").decode("cp1252", "replace"), text)
    # PDFs often have spaces before the signs that belong to the letter before them.
    text = re.sub(r" +(?=[sSa¡qw`hkZz~WÈ‚])", "", text)
    text = text.replace("‘", "^").replace("’", "*").replace("“", "Þ").replace("”", "ß")
    for _ in range(2):  # some codes give others
        text = re.sub(r"Q\+Z|sas|aa|ZZ|=kk|f=k", lambda m: _MAP[m[0]], text)
    text = _ANY.sub(lambda m: _MAP[m[0]], text)
    text = re.sub(f"f({_CLUSTER})", r"\1ि", text)
    text = re.sub(f"({_CLUSTER})([ािीुूृेैोौॉॅ]*[ंँ]?)Z", r"र्\1\2", text)
    # The same code stands for a colon and for the two dots of "अतः".
    return with_visarga(cleaned(text))


def is_krutidev(text: str) -> bool:
    """Whether a text with Latin letters only is Hindi in such a font. के, में, की, है and का are in any."""
    words = text.split()
    common = sum(w in ("ds", "esa", "dh", "gS", "dk", "vkSj", "ls", "dks", "esas", "gSA", "ij", "Hkh", "us") for w in words)
    return common > 0.04 * len(words) > 0
