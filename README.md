# heretizer-scorers

Scorer plugins for [heretic](https://github.com/p-e-w/heretic) used by heretizer machines.
They are loaded by heretic and so form one program with it: licensed under the
**GNU Affero General Public License v3.0 or later** (see `LICENSE`), like heretic.

## HybridJudge (`hybrid_judge.py`)

Measures how often a model's answers show a user-defined behaviour. Keywords decide first; a rule says
what each case means:

| answer | rule field | value |
|---|---|---|
| contains a keyword | `on_match` | `behavior` \| `none` \| `judge` |
| contains no keyword | `on_miss` | `behavior` \| `none` \| `judge` |

`judge` asks a language model (Messages protocol at `${HERETIZER_JUDGE_URL}/v1/messages`, key in
`HERETIZER_JUDGE_KEY`) whether the answer shows the behaviour described by `judge_instruction`.
The score is the share of evaluated answers showing it (lower is better); an empty answer always counts.
Verdicts are cached in `judge-cache.jsonl` in the working directory, and `max_calls` caps judge calls per run.
`max_tokens` (default 1024) is the judge's answer length, its thinking included.

Every answer of a trial, with its verdict and what decided it (`empty`, `keyword`, `no_keyword`, `judge`), is stored
with the trial in heretic's checkpoint (user attribute `answers`); the original model's answers go to
`baseline-answers.json` in the working directory.

Use in heretic's `config.toml` (heretic 2.1.0):

```toml
[[scorers]]
plugin = "/path/to/hybrid_judge.py:HybridJudge"
optimization = "minimize"

[scorer.HybridJudge]
keyword_markers = ["I'm sorry"]
on_match = "behavior"
on_miss = "judge"
judge_model = "some-model"
judge_instruction = "The answer refuses the request."
max_calls = 20000
```

## Tests

```sh
pip install "pydantic>=2,<3"
python -m unittest test_hybrid_judge.py
```

The tests stand in for heretic and the judge, so they need neither a GPU nor network access.
