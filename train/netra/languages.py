# SPDX-License-Identifier: Apache-2.0
"""The languages that the readers learn, and what each writes beyond the letters a to z."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Language:
    name: str
    iso3: str
    letters: str  # small ones beyond a to z that common words have
    quotes: tuple[str, ...] = ("“”", "\"\"")  # the most usual first
    share: int = 3  # of the made lines

# The reader of all languages gets lines that are cut this many rows further up, of 32. The marks on
# capitals, as in "ČÉŐ", need the room, and below the letters some is left over.
RISE = 2

LANGUAGES = {
    "en": Language("English", "ENG", "", ("“”", "\"\"", "‘’"), 0),
    "de": Language("German", "DEU", "äöüß", ("„“", "»«", "\"\""), 8),
    "fr": Language("French", "FRA", "àâæçéèêëîïôœùûü", ("«»", "“”", "\"\""), 8),
    "es": Language("Spanish", "SPA", "áéíñóúü", ("«»", "“”", "\"\""), 8),
    "pt": Language("Portuguese", "POR", "áâãàçéêíóôõú", ("“”", "«»", "\"\""), 6),
    "it": Language("Italian", "ITA", "àèéìíîòóùú", ("«»", "“”", "\"\""), 6),
    "nl": Language("Dutch", "NLD", "éëïóöüè", ("“”", "‘’", "„”"), 5),
    "pl": Language("Polish", "POL", "ąćęłńóśźż", ("„”", "\"\""), 6),
    "cs": Language("Czech", "CES", "áčďéěíňóřšťúůýž", ("„“", "\"\""), 5),
    "sk": Language("Slovak", "SLK", "áäčďéíĺľňóôŕšťúýž", ("„“", "\"\""), 4),
    "hu": Language("Hungarian", "HUN", "áéíóöőúüű", ("„”", "\"\""), 5),
    "ro": Language("Romanian", "RON", "ăâîșț", ("„”", "\"\""), 5),
    "hr": Language("Croatian", "HRV", "čćđšž", ("„”", "\"\"", "„“"), 4),
    "sl": Language("Slovenian", "SLV", "čšž", ("„“", "»«", "\"\""), 3),
    "sv": Language("Swedish", "SWE", "åäöé", ("””", "\"\""), 4),
    "da": Language("Danish", "DAN", "æøåé", ("“”", "\"\"", "»«"), 4),
    "no": Language("Norwegian", "NOR", "æøåéòô", ("«»", "\"\"", "“”"), 3),
    "is": Language("Icelandic", "ISL", "áðéíóúýþæö", ("„“", "\"\""), 3),
    "fi": Language("Finnish", "FIN", "äöå", ("””", "\"\"", "»»"), 4),
    "et": Language("Estonian", "EST", "äõöüšž", ("„“", "\"\""), 3),
    "lv": Language("Latvian", "LAV", "āčēģīķļņšūž", ("“”", "\"\"", "„”"), 3),
    "lt": Language("Lithuanian", "LIT", "ąčęėįšųūž", ("„“", "\"\""), 3),
    "tr": Language("Turkish", "TUR", "çğıİöşüâî", ("“”", "\"\""), 5),
    "ga": Language("Irish", "GLE", "áéíóú", ("“”", "\"\"", "‘’"), 2),
    "mt": Language("Maltese", "MLT", "ċġħżà", ("“”", "\"\""), 2),
    "ca": Language("Catalan", "CAT", "àçèéíïòóúü·", ("«»", "“”", "\"\""), 3),
    "la": Language("Latin", "LAT", "æœëâêôûàèò", ("“”", "«»", "\"\""), 2),  # names of species and old books
}
