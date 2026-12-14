# Data: Blog Authorship Corpus

`blogs/` holds the full [Blog Authorship Corpus](https://u.cs.biu.ac.il/~koppel/BlogCorpus.htm) (Schler, Koppel, Argamon and Pennebaker, "Effects of Age and Gender on Blogging", 2006). It's posts from 19,320 blogger.com bloggers, collected in August 2004: 679,364 posts, 806 MB.

It's committed to the repo as is: no download script is needed, and nothing here is generated. These files are byte-for-byte identical to `blogs.zip` from the corpus website.

## Files

There's one file per blogger, holding all of their posts. The labels are in the filename:

```
<blogger_id>.<gender>.<age>.<industry>.<star_sign>.xml
1000331.female.37.indUnk.Leo.xml
```

| Field | Values |
|---|---|
| gender | `female` or `male`, 9,660 each |
| age | 13-17, 23-27 or 33-48. There are no bloggers aged 18-22 or 28-32, so the ages fall into three separate bands. |
| industry | 40 categories; `indUnk` (unknown) for 6,827 bloggers |
| star sign | 12 signs |

The project predicts **age group** and **gender**:

| Age group | Bloggers |
|---|---|
| 13-17 | 8,240 |
| 23-27 | 8,086 |
| 33+ (33-48) | 2,994 |

Inside each file, posts come as `<date>` and `<post>` pairs inside one `<Blog>` element:

```
<Blog>
<date>31,May,2004</date>
<post>
      Well, everyone got up and going this morning. ...
</post>
...
</Blog>
```

## Quirks to know about

- **The files aren't valid XML.** They contain stray markup and HTML entities, and some files are in Windows-1252 rather than UTF-8. Use `read_posts()` in [`llm/data_prep.py`](../llm/data_prep.py), as every model in the project does. It extracts the posts with a regex, decodes both encodings, removes leftover HTML and drops empty posts.
- **Links were replaced with the word `urlLink`** when the corpus was made, so it shows up all through the text.
- **The text is informal on purpose.** Slang, misspellings and emoticons are kept, because they're age and gender signals.

## How the project uses it

`llm/data_prep.py` reads labels from the filenames, and `llm/data/split.csv` assigns each blogger to train, validation or test (80/10/10 by author, stratified by age group and gender). All three model families (`linear_models/`, `distilbert/`, `llm/`) read the posts from here and use that split.
