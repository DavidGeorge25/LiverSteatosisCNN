"""Third-party detectors run as independent baselines.

Nothing in here is ours. Each module wraps a published, externally-validated
tool so its output can be put next to `mashpath`'s on the same tiles, with the
same tissue mask and the same MPP. The point is a second opinion that was not
tuned on this cohort -- agreement is evidence the pseudo-labels are real,
disagreement localises exactly which structures the two methods argue about.
"""
