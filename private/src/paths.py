"""Single source of truth for project paths (public vs private split, 2026-12-27)."""
import os
SRC = os.path.dirname(os.path.abspath(__file__))
PRIVATE = os.path.dirname(SRC)
PROJECT = os.path.dirname(PRIVATE)
PUBLIC = os.path.join(PROJECT, 'public')
OWN = os.environ.get('OWN_DIR', os.path.join(PRIVATE, 'own'))       # packings from our code only
RESEARCH = os.path.join(PRIVATE, 'research')
ATTACK = os.path.join(PRIVATE, 'attack')                              # our improvements on public starts
NOTEBOOK = os.path.join(PRIVATE, 'notebook_main')   # the one notebook (MODE CHANGE 3)
SUBMISSIONS = os.path.join(PROJECT, 'submissions')
BANK = os.path.join(SUBMISSIONS, 'bank')                              # best verified per n, any source
BEST_KNOWN = os.path.join(PUBLIC, 'best_known.csv')
if not os.path.exists(BEST_KNOWN):   # cloud clones have no public/: use the bundled side list (n, L only)
    BEST_KNOWN = os.path.join(RESEARCH, 'best_known_L.csv')
REFERENCE = os.path.join(PUBLIC, 'reference')
COMPETITION = os.path.join(PUBLIC, 'competition')
SAMPLE = os.path.join(COMPETITION, 'data', 'sample_submission.csv')
