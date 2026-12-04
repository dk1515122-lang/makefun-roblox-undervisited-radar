# Undervisited Radar

Ranks the games in a Roblox snapshot that sit under 25,000 total visits by how likely each is to pass 100,000 visits within the 30 days after the snapshot — likeliest first, at most 10 ids, and an empty list for a week in which nothing is expected to break out.

The model blends a logistic P(breakout) head with a ridge predicted-value head (50/50 by rank percentile) over 19 per-game features, and sizes the list from a week-level regression shrunk toward a week-kind prior. It reads `/input/<id>.in` and writes `/output/<id>.out`, runs offline on the Python 3.13 standard library alone, and is deterministic: two runs over the same input are byte-identical.

Built for the make.fun bounty [Undervisited Radar](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4).

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/dk1515122-lang/makefun-roblox-undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/dk1515122-lang/makefun-roblox-undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
