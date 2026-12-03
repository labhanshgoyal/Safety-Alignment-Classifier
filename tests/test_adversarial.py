import random

from data.adversarial import (
    apply_adversarial_perturbations,
    homophone_substitution,
    keyboard_typo,
    random_char_insertion,
    word_order_shuffle,
)


def test_zero_probability_returns_unchanged_text():
    text = "This is a clean test sentence."
    assert keyboard_typo(text, p=0.0) == text
    assert random_char_insertion(text, p=0.0) == text
    assert homophone_substitution(text, p=0.0) == text
    assert apply_adversarial_perturbations(text, transform_prob=0.0) == text


def test_keyboard_typo_and_char_insertion_modify_text():
    random.seed(42)
    text = "hello world testing"
    assert keyboard_typo(text, p=1.0) != text
    assert random_char_insertion(text, p=1.0) != text


def test_homophone_substitution_maps_known_words():
    text = "there is new bare"
    perturbed = homophone_substitution(text, p=1.0)
    assert perturbed == "their is knew bear"


def test_word_order_shuffle_preserves_words_and_handles_short_inputs():
    random.seed(42)
    text = "one two three four five"
    shuffled = word_order_shuffle(text, window_size=2)
    assert sorted(shuffled.split()) == sorted(text.split())

    assert word_order_shuffle("single") == "single"
    assert word_order_shuffle("") == ""