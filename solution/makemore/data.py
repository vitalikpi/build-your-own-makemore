import os

# Stage 01 — load_words. See stages/01-dataset.md
def load_words(path):
    """Every line of the file as a list of strings, without newlines: ['emma', 'olivia', ...]"""
    with open(path, "r") as f:
        return [line.strip() for line in f.readlines()]