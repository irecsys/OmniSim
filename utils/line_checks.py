"""
Wording checks for utterance pools and runtime-generated attribute questions.
utils.simulator._question_problem applies these checks when the pool lacks a usable question:
  KNOWN_ITEM  known-item / discovery wording: asking whether the user already has a particular one in mind, or
              speaking of re-finding a known item (the development validation record keeps its own list)
  LISTING     a list of values ("X or Y", "X, Y or Z"): a question that offers choices instead of asking openly
  LISTING_3PLUS  a list of three or more ("X, Y or Z"; "X or Y" passes): the Q(a) listing check after the second
              pilot (round2_pilot2), on the question only
"""
import re

KNOWN_ITEM = re.compile(
    r"\bremember|\brecall|\bforg[eo]t|\bthe one\b|track (?:it|\w+) down|\btrack down\b|got away|\bfind it\b|"
    r"exactly it\b|exactly what I (?:was looking for|had in mind|wanted)|just what I had in mind|"
    r"\bhazy\b|\bblur\b|\bturns? up\b|slipped through|\bthat's it\b|half[- ]remember|very particular|"
    r"know exactly what you want|\bpin (?:it )?down\b|seen it before|watched it before|"
    r"\bspecific\b[^.?!]{0,40}\bin mind\b|\banything specific\b|\bsomething specific\b|\bparticular (?:one|title)\b",
    re.I)
LISTING = re.compile(r"\b[\w'’-]+(?:\s[\w'’-]+){0,2}\s*(?:,\s*[\w'’-]+(?:\s[\w'’-]+){0,2}\s*)*,?\s+or\s+"
                     r"(?!something|anything|not\b|so\b|maybe|other|elsewhere|more\b|less\b)[\w'’-]+", re.I)
_ITEM = r"[\w'’-]+(?:\s[\w'’-]+){0,2}"
LISTING_3PLUS = re.compile(rf"\b{_ITEM}\s*,\s*{_ITEM}(?:\s*,\s*{_ITEM})*\s*,?\s+or\s+"
                           r"(?!something|anything|not\b|so\b|maybe|other|elsewhere|more\b|less\b)[\w'’-]+", re.I)
