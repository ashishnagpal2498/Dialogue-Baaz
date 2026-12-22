# NFKC Normalization 
To perform NFKC (Normalization Form Compatibility Composition) normalization in Python, use the built-in unicodedata.normalize('NFKC', text) function

NFKC folds look-alike characters together (and turns the single "…" character into "..."). It basically converts stylized characters into its standard equivalent

NFKC processes strings in two steps:
1. Compatibility Decomposition (K). Replaces stylistic or compatibility variants (like full-width letters, superscripts, circled numbers, and ligatures) with their standard, plain equivalents.
2. Canonical Composition (C). Combines base characters and separate accent/combining marks into single precomposed characters (e.g., merging e + \u0301 into é)

Because NFKC alters formatting—turning 2⁵ into 25 or ½ into 1⁄2—avoid using it when exact formatting or mathematical meaning must be preserved (such as storing passwords, displaying user-formatted rich text, or parsing mathematical expressions). Always keep the original string alongside the normalized version for display

```python
    text = unicodedata.normalize("NFKC", str(text))
    for fancy, plain in _SMART_PUNCTUATION.items():
        text = text.replace(fancy, plain)
```

# Methods

## LRU Cache
In Python, you can implement an LRU (Least Recently Used) cache either by using the built-in `@functools.lru_cache` decorator for function memoization or by building a custom class using `collections.OrderedDict` for manual key-value storage

For most use cases—such as caching expensive calculations, recursive functions, or I/O calls—use the lru_cache decorator from the standard functools module. It automatically stores function return values up to a set limit and discards the oldest unused entries when full.

## Zip
zip() is a built-in Python function that allows you to iterate over multiple lists (or other iterables) simultaneously, taking one element from each iterable at a time.
Basically it returns list of tuples
```python
[
    ("3 Idiots", "College life", "Comedy"),
    ("Dangal", "Competition", "Drama"),
    ("PK", "Alien", "Sci-Fi")
]
```

If the length of the iterables are different then It stops when the shortest iterable runs out of elements.

Example lists
```python
movies = ["3 Idiots", "Dangal", "PK"]
situations = ["College life", "Competition", "Alien"]
tags = ["Comedy", "Drama", "Sci-Fi"]
```

If we want to iterate 3 list together - we basically use the for loop iterator and access each element in it like - 

```python
    for i in range(len(movies)):
    m = movies[i]
    s = situations[i]
    t = tags[i]

    print(m, s, t)
```

With zip we can directly access the elements
```python
for m, s, t in zip(movies, situations, tags):
    print(m, s, t)
```

## Enumerate

## List

Using list with a dictionary will convert the keys to an array
```python
abc = {
    "name": "Ashish",
    "place": "Toronto"
}
list(abc) # [name,place]
```

## Json Loads


# Topics
- List, dictionary and set comprehensions.
- Lambda functions.



*args and **kwargs.



Ternary operators.



map(), filter() and zip().



enumerate() and any() / all().



Slicing and unpacking.



yield and generators.



Decorators.



Chained method calls.



** and * operators.

Nested functions and callbacks.
