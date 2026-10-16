"""A browsable page for the pseudo-labels themselves.

Contact sheets answer "does this look broadly right". They cannot answer "why
was *that* white blob not labelled", which is the question anyone who looks at
the viewer for more than a minute ends up asking. This package exports every
decision the detector made on a tile as its own toggleable layer -- accepted
fat, microvesicular candidates, and each class of rejection, including the
vessel and lumen rules -- so the answer is one click rather than a re-run.

Static output: images plus one JSON manifest plus one HTML file. No server, no
Python at view time.
"""
